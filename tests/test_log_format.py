"""
Two logging defects from the 2026-09-26 prod audit.

1. Six logger calls used "%,.0f" — the thousands-separator flag is only
   valid in str.format/f-strings, never in %-formatting. Handler.emit
   catches the ValueError and drops the rendered record from every handler
   (a "--- Logging error ---" traceback goes to stderr instead), so "BUY",
   "SELL", "Stop-loss placed", "TAKE-PROFIT: sold", "Grid ..." and the
   per-cycle portfolio line never appeared as log lines.
2. httpx logs every Telegram getUpdates poll at INFO with the bot token in
   the URL: >1.6M plaintext copies across the log files.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_log_format -v
"""
import logging
import pathlib
import re
import unittest

import main  # noqa: F401 — applies the process logging configuration

ROOT = pathlib.Path(__file__).resolve().parent.parent
# "%,.0f" / "%,d" etc. — a thousands separator inside a %-conversion
INVALID_PERCENT_FORMAT = re.compile(r"%,\.?\d*[dfeg]")


class PercentFormatStrings(unittest.TestCase):
    def test_no_source_uses_a_thousands_separator_in_percent_format(self):
        offenders = []
        for path in sorted(ROOT.glob("*.py")):
            for lineno, line in enumerate(path.read_text().splitlines(), 1):
                if INVALID_PERCENT_FORMAT.search(line):
                    offenders.append(f"{path.name}:{lineno}: {line.strip()}")
        self.assertEqual(offenders, [], "\n".join(offenders))


class HttpxNoise(unittest.TestCase):
    def test_httpx_logger_has_its_own_warning_level(self):
        # The logger's OWN level, not the effective one — the effective level
        # would pass vacuously if anything raised the root logger's level.
        self.assertGreaterEqual(
            logging.getLogger("httpx").level, logging.WARNING,
            "httpx INFO lines carry the Telegram bot token in the URL",
        )


if __name__ == "__main__":
    unittest.main()
