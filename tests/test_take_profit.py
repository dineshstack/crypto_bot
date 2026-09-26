"""
Bot-managed take-profit exit path (2026-09-26 prod audit).

(a) 36 ETH take-profit orders were rejected with -1013 NOTIONAL in Aug 2026
    because take_profit_sell checked LOT_SIZE but never the minimum notional.
    Dust must be refused BEFORE it is submitted.
(b) Those rejections were invisible: _check_execution_health was wired only
    on the execute() path, never on take-profit. A rejected take-profit is an
    exchange outcome and must feed the monitor.
(c) The success line used "%,.0f", which %-formatting cannot render — logging
    dropped the record.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_take_profit -v
"""
import asyncio
import math
import unittest

import executor
import main

ETH = "ETH/USDT"


class FakeExchange:
    """Just enough of ccxt.binance for the take-profit path."""

    def __init__(self, cost_min=5.0, amount_min=0.0001, reject: str | None = None):
        self.markets = {ETH: {"limits": {"cost": {"min": cost_min},
                                         "amount": {"min": amount_min}}}}
        self.reject = reject
        self.orders: list[tuple] = []
        self.cancelled: list[str] = []
        self.balance = {"ETH": {"free": 1.0}}

    def amount_to_precision(self, symbol, qty):
        return f"{math.floor(qty * 1e4) / 1e4:.4f}"  # ccxt truncates to the step

    def fetch_open_orders(self, symbol):
        return [{"id": "resting-stop"}]  # the position's stop-loss

    def cancel_order(self, order_id, symbol):
        self.cancelled.append(order_id)

    def fetch_balance(self):
        return self.balance

    def create_market_sell_order(self, symbol, qty):
        if self.reject:
            raise Exception(self.reject)
        self.orders.append((symbol, qty))
        return {"filled": qty, "cost": qty * 2500.0}


class TakeProfitSell(unittest.TestCase):
    def test_dust_below_min_notional_is_refused_before_submit(self):
        ex = FakeExchange(cost_min=5.0)
        # 0.0002 ETH @ $2,500 = $0.50 — clears LOT_SIZE, fails NOTIONAL
        result = executor.take_profit_sell(ex, ETH, 0.0002, 2000.0, 2500.0)
        self.assertFalse(result["success"])
        self.assertFalse(result["submitted"], "dust must never reach the exchange")
        self.assertIn("notional", (result["error"] or "").lower())
        self.assertEqual(ex.orders, [])
        self.assertEqual(ex.cancelled, [], "refuse BEFORE touching the resting stop")

    def test_position_above_min_notional_is_sold(self):
        ex = FakeExchange(cost_min=5.0)
        result = executor.take_profit_sell(ex, ETH, 0.01, 2000.0, 2500.0)  # $25
        self.assertTrue(result["success"])
        self.assertEqual(ex.orders, [(ETH, 0.01)])
        self.assertEqual(ex.cancelled, ["resting-stop"])  # not orphaned after going flat

    def test_success_line_is_actually_written_to_the_log(self):
        ex = FakeExchange(cost_min=5.0)
        with self.assertLogs("executor", level="INFO") as captured:
            executor.take_profit_sell(ex, ETH, 0.01, 2000.0, 2500.0)
        self.assertTrue(any("TAKE-PROFIT: sold" in line for line in captured.output),
                        captured.output)


class TakeProfitExecutionHealth(unittest.TestCase):
    def setUp(self):
        self.events: list[tuple] = []
        self._orig = {
            "get_position": main.db.get_position,
            "update_position": main.db.update_position,
            "log_trade": main.db.log_trade,
            "log_event": main.db.log_event,
            "notify": main.notify,
            "take_profit_sell": main.executor.take_profit_sell,
        }

        async def fake_notify(text, *a, **k):
            pass

        main.db.get_position = lambda symbol: {"qty": 0.5, "cost": 1000.0, "avg_entry": 2000.0}
        main.db.update_position = lambda *a, **k: None
        main.db.log_trade = lambda *a, **k: "1"
        main.db.log_event = lambda *a, **k: self.events.append(a)
        main.notify = fake_notify
        main._exec_window = []
        main._exec_alerted = False

    def tearDown(self):
        main.db.get_position = self._orig["get_position"]
        main.db.update_position = self._orig["update_position"]
        main.db.log_trade = self._orig["log_trade"]
        main.db.log_event = self._orig["log_event"]
        main.notify = self._orig["notify"]
        main.executor.take_profit_sell = self._orig["take_profit_sell"]
        main._exec_window = []
        main._exec_alerted = False

    def test_exchange_rejection_feeds_the_execution_health_monitor(self):
        # +30% vs avg entry → take-profit fires; the exchange rejects it
        main.executor.take_profit_sell = lambda *a, **k: {
            "action": "sell", "amount_usd": 0.0, "btc_amount": 0.0, "order": None,
            "success": False, "submitted": True, "take_profit": True,
            "error": "binance -1013 Filter failure: NOTIONAL",
        }
        snap = {"symbol": ETH, "price": 2600.0}
        for _ in range(main.EXEC_FAIL_ALERT):
            sold = asyncio.run(main._check_take_profit(FakeExchange(), snap))
            self.assertFalse(sold)
        self.assertEqual(main._exec_window.count(False), main.EXEC_FAIL_ALERT)
        self.assertEqual(sum(1 for e in self.events if e[0] == "execution_failure"), 1,
                         self.events)

    def test_gate_skip_does_not_count_as_an_execution_outcome(self):
        # Refused before submission (dust) — the monitor must ignore it
        main.executor.take_profit_sell = lambda *a, **k: {
            "action": "sell", "amount_usd": 0.0, "btc_amount": 0.0, "order": None,
            "success": False, "submitted": False, "take_profit": True,
            "error": "TP notional $0.50 below exchange minimum $5.00",
        }
        asyncio.run(main._check_take_profit(FakeExchange(), {"symbol": ETH, "price": 2600.0}))
        self.assertEqual(main._exec_window, [])


if __name__ == "__main__":
    unittest.main()
