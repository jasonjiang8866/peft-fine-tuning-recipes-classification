"""The timeout record cannot substitute progress counts for benchmark evidence."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import speedrun_timeout as receipt


class TimeoutTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(receipt.SOURCE.read_text())

    def test_archived_progress(self):
        self.assertEqual(hashlib.sha256(receipt.SOURCE.read_bytes()).hexdigest(),
                         "cc9871cbcc619b27a67587fb2c9a793ff8480512d1d2f00583bfe02e12ff6264")
        result = receipt.replay()
        self.assertIsNone(result["score_pct"])
        self.assertEqual(result["accepted_trajectories"], 0)
        self.assertEqual((result["last_observed_count"], result["planned_trajectories"]), (15, 20))
        self.assertEqual((result["smoke_markers"], result["confirmation_markers"]), (4, 11))
        self.assertEqual(len(result["missing"]), 42)
        self.assertEqual(len(set(result["missing"])), 42)
        self.assertEqual(sum(p.endswith("eval.jsonl") for p in result["missing"]), 20)
        self.assertAlmostEqual(result["gap_median_s"], 427.042)
        self.assertLess(result["required_mean_gap_s"], result["gap_min_s"])
        self.assertAlmostEqual(result["scenario_minutes_before_cleanup"]["median_observed"],
                               120.39328333)
        self.assertAlmostEqual(result["allocation_s"], 5085.082)

    def test_reject_unexpected_fields_and_other_receipts(self):
        for change in ({"score_pct": 0}, {"extra": "placeholder"}, {"experiment_files": 1},
                       {"stage": "speedrun-smoke-115m"}, {"successive_absent_reads": 1},
                       {"timeout_ms": 1234}, {"allocation_elapsed_ms": 5401000},
                       {"poll_guard_s": 0}, {"experiment_files": False}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                receipt.audit(self.data | change)

    def test_reject_progress_gaps_and_reversals(self):
        markers = self.data["progress"]
        for bad in (markers[1:], markers[:8] + markers[9:], markers + markers[-1:],
                    markers[:3], markers[:7], markers[:-1] + [[markers[-1][0], 15, 1]],
                    markers[:-1] + [[markers[-1][0], 15, self.data["timeout_ms"]]]):
            with self.assertRaises(ValueError):
                receipt.audit(self.data | {"progress": bad})
