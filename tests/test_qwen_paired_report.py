"""CPU checks for combining the two confirmation batches."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "runpod/qwen"), *sys.path]):
    import paired_report as paired


class PairedReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # The controller checks full GPU evidence; these tests exercise the report's extra checks.
        verifier = patch.object(paired, "verify")
        self.verify = verifier.start()
        self.addCleanup(verifier.stop)

    def batch(self, scope, commit="a", hashes=None, missing_arm=False, below_target=None,
              runtime="2.9", recipe=None):
        files = {}

        def add(path, value):
            files["performance/" + path] = {"text": json.dumps(value)}

        add("resolved-config.json", {"data_sha256": paired.DATA_SHA256 if hashes is None else hashes})
        for split, digest in paired.MANIFEST_SHA256.items():
            files[f"performance/{split}-examples.json"] = {"sha256": digest}
        gpu = "NVIDIA GeForce RTX 4090"
        runs = []
        for seed in paired.TWO_B_SEEDS[scope]:
            for mode in (("muon", "adamw") if seed % 2 else ("adamw", "muon")):
                if missing_arm and seed == 46 and mode == "muon":
                    continue
                scores = {"eval_accuracy": .75, "eval_f1": .75 + (.01 if mode == "muon" else 0)}
                row = {
                    "environment": {"gpu": gpu, "git_commit": commit, "git_dirty": False, "python": "3.12",
                                    "cuda_runtime": "12.8", "versions": {"torch": runtime}},
                    "config": dict(recipe or {}, data_root=f"/{commit}/data"),
                    "validation": scores, "test": scores,
                    "timing": {"mean_ms": 101 if mode == "muon" else 100},
                    "peak_cuda": {"train": {"allocated_mib": 1024}},
                }
                if scope == paired.EQUAL_TIME:
                    row["config"]["step_budget_seconds"] = 180
                    missed = (seed, mode) == below_target
                    row.update(global_steps=200 if missed else 170, train_wall_seconds=185,
                               step_budget={"elapsed_seconds": 175 if missed else 180.3,
                                            "outcome": "step_limit" if missed else "reached"})
                if scope == paired.MATCHED_FIXED:
                    row.update(global_steps=200, step_time_ms=[{"step": i+1, "ms": 1000} for i in range(200)],
                               train_wall_seconds=201)
                    if mode == "muon":
                        scores["eval_f1"] += {51: .02, 52: 0, 53: -.01, 54: .03}[seed]
                if scope == paired.DUAL:
                    missed = (seed, mode) == below_target
                    row.update(global_steps=200, step_time_ms=[{"ms": 1000}] * 200, train_wall_seconds=201,
                               timed_snapshot={"step": None, "elapsed_seconds": 179} if missed else
                               {"step": 180, "elapsed_seconds": 180, "validation": scores})
                add(f"{mode}-{seed}/result.json", row)
                runs.append({"seed": seed, "mode": mode})
        add("summary.json", {"runs": runs})
        path = self.root / (scope + ".zip")
        with ZipFile(path, "w") as archive:
            archive.writestr("allocation.json", json.dumps(dict(scope=scope, gpu=gpu, image=paired.IMAGE,
                                                                sha=commit, pod_id="pod")))
            archive.writestr("worker.json", json.dumps({"status": "passed", "files": files}))
            archive.writestr("cleanup.json", json.dumps({"absent": True}))
        return path

    def test_equal_time_report_requires_all_eight_targets(self):
        complete = paired.report("equal-time", [self.batch(paired.EQUAL_TIME)])
        self.assertEqual(complete["comparison_status"], "complete")
        self.assertTrue(complete["quality_first_muon"])
        self.assertEqual(complete["muon_wins"], 4)
        self.assertEqual([p["seed"] for p in complete["pairs"]], [51, 52, 53, 54])
        self.assertEqual(complete["pairs"][0]["muon"]["global_steps"], 170)
        missed = paired.report("equal-time", [self.batch(paired.EQUAL_TIME, below_target=(52, "adamw"))])
        self.assertEqual(missed["comparison_status"], "incomplete")
        self.assertEqual(missed["pairs"][1]["below_target"], ["adamw"])
        for k in ("means", "muon_wins", "validation_delta_pp", "quality_first_muon"):
            self.assertNotIn(k, missed)

    def test_dual_endpoints_requires_every_pair_for_the_primary_mean(self):
        for missed in (None, (58, "adamw")):
            result = paired.report("dual-endpoints", [self.batch(paired.DUAL, below_target=missed)])
            self.assertAlmostEqual(result["fixed_mean_gap_pp"], 1.)
            self.assertEqual(result["timed_complete_pairs"], 3 if missed else 4)
            self.assertEqual("timed_mean_gap_pp" in result, missed is None)
            if missed is None:
                self.assertTrue(result["timed_quality_first_muon"])
                for endpoint in result["timed_leave_one_out_range_pp"]:
                    self.assertAlmostEqual(endpoint, 1.)

    def test_confirmation_in_reverse_upload_order(self):
        a, b = [self.batch(scope) for scope in paired.CONFIRMATION_SEEDS]
        result = paired.report("confirmation", [b, a])
        self.assertEqual(self.verify.call_count, 2)
        self.assertEqual([p["seed"] for p in result["pairs"]], list(range(45, 51)))
        self.assertEqual(result["muon_wins"], 6)
        for v in (result["validation_delta_pp"], result["muon_step_overhead_pct"],
                  *result["leave_one_seed_out_range_pp"]):
            self.assertAlmostEqual(v, 1.)

    def test_rejects_incomplete_duplicate_and_mismatched_batches(self):
        first, second = paired.CONFIRMATION_SEEDS
        a = self.batch(first)
        for paths, message in (([a], "Missing scopes"), ([a, a], "duplicate scope"),
                               ([a, self.batch(second, commit="b")], "different training commits")):
            with self.assertRaisesRegex(ValueError, message):
                paired.report("confirmation", paths)
        for options, message in (({"hashes": {}}, "dataset differs"), ({"missing_arm": True}, "arm")):
            with self.assertRaisesRegex(ValueError, message):
                paired.report("confirmation", [self.batch(first, **options)])

    def test_matched_budgets_difference_of_paired_gaps(self):
        timed = self.batch(paired.EQUAL_TIME, commit="archived")
        fixed = self.batch(paired.MATCHED_FIXED, commit="companion")
        with patch.object(paired, "EQUAL_TIME_SHA256", hashlib.sha256(timed.read_bytes()).hexdigest()):
            result = paired.report("matched-budgets", [timed, fixed])
            self.assertEqual((result["equal_time_commit"], result["fixed_steps_commit"]), ("archived", "companion"))
            self.assertEqual([p["seed"] for p in result["pairs"]], [51, 52, 53, 54])
            for p, change in zip(result["pairs"], [2, 0, -1, 3]):
                self.assertAlmostEqual(p["validation_gap_change_pp"], change)
            self.assertAlmostEqual(result["mean_equal_time_gap_pp"], 1.)
            self.assertAlmostEqual(result["mean_fixed_steps_gap_pp"], 2.)
            self.assertAlmostEqual(result["mean_validation_gap_change_pp"], 1.)
            lo, hi = result["leave_one_seed_out_gap_change_range_pp"]
            self.assertAlmostEqual(lo, 1/3)
            self.assertAlmostEqual(hi, 5/3)
            for paths in ([timed], [fixed, timed], [timed, timed], [timed, self.batch("2b-all")]):
                with self.assertRaises(ValueError):
                    paired.report("matched-budgets", paths)
            for drift in ({"runtime": "other"}, {"recipe": {"batch_size": 99}}):
                with self.assertRaisesRegex(ValueError, "recipes or runtime"):
                    paired.report("matched-budgets", [timed, self.batch(paired.MATCHED_FIXED, **drift)])
        with self.assertRaisesRegex(ValueError, "original equal-time ZIP"):
            paired.report("matched-budgets", [timed, fixed])
