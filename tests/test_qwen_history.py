"""Regression checks for the offline, paired 2B history."""
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "runpod/qwen"), *sys.path]):
    import history_archive as archive
    from paired_report import MANIFEST_SHA256, TWO_B_SEEDS
    try:
        import numpy as np
    except ModuleNotFoundError:
        np = None
    else:
        import history_report as replay


class ArchiveTests(unittest.TestCase):
    def test_complete_archive_and_pinned_row_order(self):
        data = archive.load_history()
        for split, digest in MANIFEST_SHA256.items():
            rows = data["examples"][split]
            examples = list(zip(rows["row_ids"], map(int, rows["labels"]), strict=True))
            self.assertEqual(len(examples), 1024)
            self.assertEqual(hashlib.sha256((json.dumps(examples, indent=2) + "\n").encode()).hexdigest(), digest)
        self.assertEqual([r["run_id"] for r in data["runs"]], list(archive.RUNS))
        count = 0
        for run in data["runs"]:
            scope = archive.RUNS[run["run_id"]][0]
            self.assertEqual(run["scope"], scope)
            self.assertEqual([p["seed"] for p in run["pairs"]], TWO_B_SEEDS[scope])
            for pair in run["pairs"]:
                for mode in archive.MODES:
                    arm = pair[mode]
                    if scope != archive.EQUAL_TIME:
                        self.assertEqual(arm["steps"], 200)
                    for key in ("validation", "test", "timed_validation"):
                        if key == "timed_validation" and scope != archive.DUAL:
                            self.assertNotIn(key, arm)
                            continue
                        self.assertIsNotNone(re.fullmatch("[0-3]{1024}", arm[key]))
                        count += len(arm[key])
        self.assertEqual(count, 94_208)

    def test_modified_data_or_unrelated_zip_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "45059026463.zip"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                archive.load_history(path)
            with self.assertRaisesRegex(ValueError, "source archive"):
                archive.export(Path(folder))


@unittest.skipIf(np is None, "NumPy replay runs in the Trainer CPU job")
class ReplayTests(unittest.TestCase):
    def test_weighted_f1_includes_absent_and_missed_classes(self):
        table = np.array([[2, 1, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
        score, classes = replay.f1(table)
        np.testing.assert_allclose(classes, [2/3, 2/3, 0, 0])
        self.assertAlmostEqual(score, 8/15)

    def test_common_resampling_preserves_exact_ties(self):
        data = archive.load_history()
        batch = data["runs"][0]
        for pair in batch["pairs"]:
            pair["muon"] = pair["adamw"]
        labels = data["examples"]["test"]["labels"]
        result = replay.summarize([batch], labels, "test", np.random.default_rng(7), 64)
        self.assertEqual(result["ties"], 3)
        self.assertEqual(result["paired_bootstrap_95_pp"], [0, 0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            replay.summarize([batch, batch], labels, "test", np.random.default_rng(7), 64)

    def test_historical_results_and_endpoint_separation(self):
        results = replay.report(archive.load_history())
        expected = {
            "fixed_200_validation": (42, 58, 12, .695557, .030346, 1.381373),
            "fixed_200_test": (42, 58, 11, .425525, -.142243, 1.030000),
            "snapshot_180s_validation": (55, 58, 3, .656660, -.974154, 2.192319),
            "separate_180s_validation": (51, 54, 2, .141019, -1.175090, 1.521126),
            "separate_180s_test": (51, 54, 3, .229215, -1.030779, 1.524496),
        }
        self.assertNotIn("snapshot_180s_test", results)
        for key, (first, last, wins, gap, lo, hi) in expected.items():
            row = results[key]
            self.assertEqual([p["seed"] for p in row["pairs"]], list(range(first, last + 1)))
            self.assertEqual(row["muon_wins"], wins)
            self.assertAlmostEqual(row["mean_delta_pp"], gap, delta=1e-6)
            np.testing.assert_allclose(row["paired_bootstrap_95_pp"], [lo, hi], atol=1e-6)
            classes = row["by_class"].values()
            self.assertAlmostEqual(sum(c["support"] * c["delta_pp"] for c in classes) / 1024, gap, delta=1e-6)
