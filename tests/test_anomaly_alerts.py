"""
Anomaly alerts (2026-09-26): the WebSocket detector fired 3,000+ volume-spike
warnings and every one went to Telegram — pure noise, since the bot takes no
action on a warning-level event. Rule: an anomaly is announced only when it
leads to an action (an emergency analysis, which announces itself once with
the trigger and then reports its decision), or is critical while the bot is
halted and cannot act.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_anomaly_alerts -v
"""
import asyncio
import unittest

import main
import ws_stream


def _event(event_type, severity, symbol="btcusdt", price=84_000.0, change=-2.4):
    return ws_stream.AnomalyEvent(
        event_type=event_type, severity=severity, symbol=symbol,
        price=price, change_pct=change, detail=f"{event_type} detail")


class AnomalyAlerts(unittest.TestCase):
    def setUp(self):
        self.sent: list[str] = []
        self._orig = (main.notify, main.bot_active, main._emergency_event,
                      getattr(main, "_emergency_trigger", None))

        async def fake_notify(text, *a, **k):
            self.sent.append(text)

        main.notify = fake_notify
        main.bot_active = True
        main._emergency_event = asyncio.Event()
        main._emergency_trigger = None

    def tearDown(self):
        (main.notify, main.bot_active, main._emergency_event,
         main._emergency_trigger) = self._orig

    def fire(self, event):
        asyncio.run(main._on_anomaly(event))

    def test_volume_spike_is_never_announced(self):
        self.fire(_event("volume_spike", "warning", change=0.0))
        self.assertEqual(self.sent, [])
        self.assertFalse(main._emergency_event.is_set())

    def test_breakout_warning_is_never_announced(self):
        self.fire(_event("breakout", "warning", change=2.3))
        self.assertEqual(self.sent, [])
        self.assertFalse(main._emergency_event.is_set())

    def test_critical_while_active_wakes_the_loop_without_its_own_message(self):
        ev = _event("flash_crash", "critical")
        self.fire(ev)
        self.assertEqual(self.sent, [], "the emergency cycle announces itself, once")
        self.assertTrue(main._emergency_event.is_set())
        self.assertIs(main._emergency_trigger, ev)

    def test_critical_while_halted_sends_one_compact_alert(self):
        main.bot_active = False
        self.fire(_event("liquidation_cascade", "critical",
                         symbol="ethusdt", price=2_600.0, change=-3.1))
        self.assertEqual(len(self.sent), 1, self.sent)
        self.assertIn("ETH", self.sent[0])
        self.assertIn("liquidation cascade", self.sent[0].lower())
        self.assertIn("halted", self.sent[0].lower())
        self.assertFalse(main._emergency_event.is_set())

    def test_emergency_wake_text_names_the_trigger(self):
        text = main._emergency_wake_text(
            _event("flash_crash", "critical", price=83_900.0, change=-2.4))
        plain = text.replace("\\", "")  # strip MarkdownV2 escapes
        self.assertIn("BTC", plain)
        self.assertIn("flash crash", plain.lower())
        self.assertIn("83,900", plain)
        self.assertIn("-2.4%", plain)


if __name__ == "__main__":
    unittest.main()
