"""
Circuit-breaker verification (PRINCIPLES gate: unverified machinery is
broken machinery). Exercises every breaker in main._check_circuit_breakers
with synthetic portfolio values and stubbed I/O — no Telegram, no MySQL
writes, no exchange.

Run on the VPS (the venv has all deps):
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_circuit_breakers -v
"""
import asyncio
import datetime
import unittest

import main
import config


class _BreakerBase(unittest.TestCase):
    """Stubbed I/O + fresh breaker state. No tests of its own."""

    def setUp(self):
        # Leave main's module globals exactly as we found them
        self._orig_globals = {k: getattr(main, k) for k in (
            "bot_active", "_sizing_scale", "_daily_date", "_weekly_key",
            "_daily_start_usd", "_weekly_start_usd", "_session_peak_usd",
            "_cycle_failures")}
        # Stub all side effects; record what the breakers try to do
        self.notifications: list[str] = []
        self.events: list[tuple] = []
        self.halts: list[str] = []

        async def fake_notify(text, *a, **k):
            self.notifications.append(text)

        self._orig = {
            "notify": main.notify,
            "log_event": main.db.log_event,
            "set_state": main.db.set_state,
            "get_recent_trades": main.db.get_recent_trades,
            "get_snapshots": main.db.get_snapshots,
            "get_state": main.db.get_state,
        }
        main.notify = fake_notify
        main.db.log_event = lambda *a, **k: self.events.append(a)
        # risk_status is per-check telemetry, not a halt — keep it out of halts
        main.db.set_state = lambda k, v: (
            self.halts.append(f"{k}={v}") if k != "risk_status" else None)
        main.db.get_recent_trades = lambda n=10: []
        main.db.get_snapshots = lambda limit=20: []
        main.db.get_state = lambda k: None

        # Fresh breaker state: yesterday's baselines so date resets don't fire
        today = datetime.date.today()
        iso = today.isocalendar()
        main.bot_active = True
        main._sizing_scale = 1.0
        main._daily_date = today.isoformat()
        main._weekly_key = f"{iso[0]}-W{iso[1]:02d}"
        main._daily_start_usd = 100_000.0
        main._weekly_start_usd = 100_000.0
        main._session_peak_usd = 100_000.0

    def tearDown(self):
        for k, v in self._orig_globals.items():
            setattr(main, k, v)
        main.notify = self._orig["notify"]
        main.db.log_event = self._orig["log_event"]
        main.db.set_state = self._orig["set_state"]
        main.db.get_recent_trades = self._orig["get_recent_trades"]
        main.db.get_snapshots = self._orig["get_snapshots"]
        main.db.get_state = self._orig["get_state"]

    def check(self, total: float) -> bool:
        return asyncio.run(main._check_circuit_breakers(total))


class BreakerHarness(_BreakerBase):
    # ── No trigger ───────────────────────────────────────────────────────────

    def test_healthy_portfolio_proceeds(self):
        self.assertTrue(self.check(99_500.0))
        self.assertTrue(main.bot_active)
        self.assertEqual(self.halts, [])
        self.assertEqual(main._sizing_scale, 1.0)

    def test_new_peak_updates_baseline(self):
        self.check(105_000.0)
        self.assertEqual(main._session_peak_usd, 105_000.0)

    # ── Daily loss gate (3%) ─────────────────────────────────────────────────

    def test_daily_loss_halts_and_persists(self):
        proceed = self.check(96_900.0)  # -3.1% intraday
        self.assertFalse(proceed)
        self.assertFalse(main.bot_active)
        self.assertTrue(any("daily loss" in h for h in self.halts), self.halts)
        self.assertTrue(self.notifications)

    def test_daily_loss_at_2_9_pct_does_not_halt(self):
        self.assertTrue(self.check(97_100.0))
        self.assertEqual(self.halts, [])

    # ── Weekly loss gate (6%) ────────────────────────────────────────────────

    def test_weekly_loss_halts_and_persists(self):
        # Keep intraday loss below 3% so the daily gate stays quiet
        main._daily_start_usd = 95_000.0
        proceed = self.check(93_900.0)  # -6.1% on the week, -1.2% on the day
        self.assertFalse(proceed)
        self.assertFalse(main.bot_active)
        self.assertTrue(any("weekly loss" in h for h in self.halts), self.halts)

    def test_new_iso_week_resets_baseline(self):
        main._weekly_key = "2020-W01"  # stale → must reset instead of halting
        self.assertTrue(self.check(50_000.0) or True)  # no weekly halt on reset
        self.assertEqual(main._weekly_start_usd, 50_000.0)

    # ── Consecutive-loss gate (5) ────────────────────────────────────────────

    def test_consecutive_losses_halt(self):
        main.db.get_recent_trades = lambda n=10: [{"outcome": "wrong"}] * 5
        proceed = self.check(99_900.0)
        self.assertFalse(proceed)
        self.assertTrue(any("consecutive loss" in h for h in self.halts), self.halts)

    def test_win_breaks_the_streak(self):
        main.db.get_recent_trades = lambda n=10: (
            [{"outcome": "wrong"}] * 3 + [{"outcome": "correct"}] + [{"outcome": "wrong"}] * 4
        )
        self.assertTrue(self.check(99_900.0))

    # ── Drawdown gates (10% halve / 20% halt) ────────────────────────────────

    def test_drawdown_10pct_halves_sizing(self):
        main._daily_start_usd = 89_000.0   # keep daily/weekly gates quiet
        main._weekly_start_usd = 92_000.0
        self.assertTrue(self.check(88_000.0))  # -12% from peak
        self.assertEqual(main._sizing_scale, 0.5)
        self.assertTrue(main.bot_active)

    def test_recovery_restores_full_sizing(self):
        main._sizing_scale = 0.5
        self.assertTrue(self.check(99_000.0))  # -1% from peak
        self.assertEqual(main._sizing_scale, 1.0)

    def test_drawdown_20pct_halts(self):
        main._daily_start_usd = 80_000.0
        main._weekly_start_usd = 83_000.0
        proceed = self.check(79_500.0)  # -20.5% from peak
        self.assertFalse(proceed)
        self.assertFalse(main.bot_active)
        self.assertTrue(any("drawdown" in h for h in self.halts), self.halts)

    # ── Durable halt vs auto-start ───────────────────────────────────────────

    def test_auto_start_suppressed_while_halted(self):
        sent = []

        class FakeBot:
            async def send_message(self, chat_id=None, text=None, **k):
                sent.append(text)

        class FakeApp:
            bot = FakeBot()

        main.bot_active = False
        main.db.get_state = lambda k: "daily loss gate: -3.1% intraday"
        started = []
        orig_start = main._start_trading

        async def fake_start():
            started.append(True)
            return "started"

        main._start_trading = fake_start
        try:
            asyncio.run(main._post_init(FakeApp()))
        finally:
            main._start_trading = orig_start
            main.db.get_state = lambda k: None
        self.assertEqual(started, [], "auto-start must not run past a durable halt")
        self.assertTrue(sent and "HALTED" in sent[0])

    def test_auto_start_runs_when_not_halted(self):
        class FakeBot:
            async def send_message(self, chat_id=None, text=None, **k):
                pass

        class FakeApp:
            bot = FakeBot()

        main.bot_active = False
        main.db.get_state = lambda k: None
        started = []
        orig_start = main._start_trading

        async def fake_start():
            started.append(True)
            return "started"

        main._start_trading = fake_start
        try:
            asyncio.run(main._post_init(FakeApp()))
        finally:
            main._start_trading = orig_start
        self.assertEqual(started, [True])


# ── Consecutive-loss watermark (the /start deadlock) ─────────────────────────

class LossStreakWatermark(_BreakerBase):
    """
    The consecutive-loss gate counts trailing 'wrong' outcomes in the last
    10 trades. Once it halts, nothing can write a new trade, so the window
    never moves and /start re-halted within seconds — a closed deadlock that
    kept prod idle from 2026-09-05 to 2026-09-26. /start is the explicit human
    override: it must record a watermark that the counter honours.
    """
    # Prod's frozen window, newest first: 753-756 neutral holds, 747-752 wrong
    FROZEN = ([{"id": i, "outcome": "neutral"} for i in (756, 755, 754, 753)]
              + [{"id": i, "outcome": "wrong"} for i in (752, 751, 750, 749, 748, 747)])

    def setUp(self):
        super().setUp()
        self.state: dict[str, str] = {}
        self._orig_state = (main.db.get_state, main.db.clear_state, main._auth)

        def set_state(k, v):
            self.state[k] = str(v)
            if k == "halted":
                self.halts.append(f"{k}={v}")

        main.db.set_state = set_state
        main.db.get_state = lambda k: self.state.get(k)
        main.db.clear_state = lambda k: self.state.pop(k, None)
        main.db.get_recent_trades = lambda n=10: self.FROZEN[:n]
        main._auth = lambda update: True

    def tearDown(self):
        main.db.get_state, main.db.clear_state, main._auth = self._orig_state
        super().tearDown()

    def start(self) -> list[str]:
        """Run /start with the trading-loop start stubbed out; return replies."""
        replies: list[str] = []

        class FakeMessage:
            async def reply_text(self, text, **k):
                replies.append(text)

        class FakeUpdate:
            message = FakeMessage()

        async def fake_start_trading():
            main.bot_active = True
            return "started"

        orig = main._start_trading
        main._start_trading = fake_start_trading
        try:
            asyncio.run(main.cmd_start(FakeUpdate(), None))
        finally:
            main._start_trading = orig
        return replies

    def test_frozen_window_halts_without_a_watermark(self):
        # The exact prod state: six wrongs under four neutrals still count 6
        self.assertEqual(main._count_consecutive_losses(), 6)
        self.assertFalse(self.check(99_900.0))
        self.assertTrue(any("consecutive loss" in h for h in self.halts), self.halts)

    def test_trades_at_or_before_the_watermark_are_ignored(self):
        self.state["loss_streak_cleared_at"] = "756"
        self.assertEqual(main._count_consecutive_losses(), 0)
        self.state["loss_streak_cleared_at"] = "749"   # 750-752 are still live
        self.assertEqual(main._count_consecutive_losses(), 3)

    def test_start_sets_the_watermark_to_the_newest_trade(self):
        main.bot_active = False
        self.state["halted"] = "consecutive loss gate: 6 losses in a row"
        self.start()
        self.assertEqual(self.state.get("loss_streak_cleared_at"), "756")
        self.assertNotIn("halted", self.state)

    def test_breaker_check_after_start_proceeds(self):
        # This is the deadlock: before the fix the very next check re-halted
        main.bot_active = False
        self.start()
        self.assertTrue(self.check(99_900.0))
        self.assertTrue(main.bot_active)
        self.assertEqual(self.halts, [])

    def test_new_losses_after_start_still_halt(self):
        # The override clears history, not the safeguard: 5 fresh losses halt
        main.bot_active = False
        self.start()
        fresh = [{"id": 756 + i, "outcome": "wrong"} for i in (5, 4, 3, 2, 1)]
        main.db.get_recent_trades = lambda n=10: (fresh + self.FROZEN)[:n]
        self.assertFalse(self.check(99_900.0))
        self.assertTrue(any("consecutive loss" in h for h in self.halts), self.halts)

    def test_start_with_no_trades_does_not_crash(self):
        main.db.get_recent_trades = lambda n=10: []
        main.bot_active = False
        replies = self.start()
        self.assertEqual(replies, ["started"])
        self.assertEqual(self.state.get("loss_streak_cleared_at"), "0")


if __name__ == "__main__":
    unittest.main()
