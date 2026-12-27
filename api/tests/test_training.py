"""Validate correction contracts without loading models, settings or customer data."""
from datetime import datetime
import unittest

from pydantic import ValidationError

from app.data_models.training import TrainingExampleIn


BASE = {
    "prompt": "  Comments on DEMO-9?  ",
    "label": "jira_context",
}


class TrainingTests(unittest.TestCase):
    def test_normalizes_optional_source_and_time_without_changing_content(self):
        item = TrainingExampleIn(**BASE, source=None, created_at="2030-02-01T01:00:00+02:00")
        self.assertEqual(item.prompt, "Comments on DEMO-9?")
        self.assertEqual(item.source, "chat")
        self.assertEqual(item.created_at, datetime(2030, 1, 31, 23, 0))

    def test_rejects_malformed_or_unsupported_fields(self):
        for changed in (
            {"label": "jira"}, {"label": ["jira_context"]},
            {"source": ""}, {"prompt": "  \t\n"}, {"prompt": "x\x00y"},
            {"source": "a\x00"}, {"prompt": "x" * 16001},
            {"created_at": "2030-02-30T00:00:00Z"}, {"approved": True},
            {"created_at": "0001-01-01T01:00:00+12:00"},
        ):
            with self.subTest(field=next(iter(changed))), self.assertRaises(ValidationError):
                TrainingExampleIn(**{**BASE, **changed})

    def test_accepts_naive_utc(self):
        item = TrainingExampleIn(**BASE, created_at="2030-01-02T03:04:05")
        self.assertEqual(item.created_at, datetime(2030, 1, 2, 3, 4, 5))

    def test_all_six_intents(self):
        for provider in ("calendar", "jira", "github"):
            for kind in ("context", "action"):
                label = provider + "_" + kind
                self.assertEqual(TrainingExampleIn(**{**BASE, "label": label}).label, label)
