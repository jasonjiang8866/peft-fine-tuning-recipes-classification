"""Regressions for live, partial evidence and the remaining campaign allowance."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from runpod import validate
from runpod.validate import ROOT, write_json

with patch.object(sys, "path", [str(ROOT / "runpod/qwen"), *sys.path]):
    from runpod.qwen import controller, worker
    from profiles import (DUAL, DUAL_REPLICATION, EQUAL_TIME, MATCHED_FIXED, SCREEN_RATES,
                          profile, select_rate, stages_for, sweep_profile)


class CleanupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.enterContext(patch.object(controller, "OUT", self.folder))
        self.enterContext(patch.object(controller.time, "sleep"))
        sha = "a" * 40
        self.enterContext(patch.dict(os.environ, GITHUB_SHA=sha))
        self.row = dict(id="pod1", name=controller.OWNER, image=controller.IMAGE, mounts=[],
                        env=dict(BENCH_OWNER=controller.REPOSITORY, BENCH_RUN=controller.OWNER,
                                 MUON_SOURCE_COMMIT=sha))
        self.state = dict(owner=controller.OWNER, image=controller.IMAGE, sha=sha,
                          pod_id="pod1", rate=1., started=1.)
        controller.save("allocation.json", self.state)
        self.receipt = self.folder / "cleanup.json"
        self.api = Mock()

    def test_cleanup_requires_explicit_empty_mounts_and_current_identity(self):
        row = self.row.copy()
        del row["mounts"]
        cases = [{}, {"mounts": None}, {"mounts": False}, {"mounts": 0}, {"mounts": ""},
                 {"mounts": ["data"]}, {"mounts": {"network": []}},
                 {"mounts": [], "name": "other"}, {"mounts": {}, "env": {}},
                 {"mounts": [], "id": "different"}, {"mounts": [], "image": "different"},
                 {"mounts": [], "env": dict(row["env"], MUON_SOURCE_COMMIT="b" * 40)}]
        inventories = [[{**row, **fields}] for fields in cases]
        inventories += [[self.row, dict(self.row, name="other")], [self.row, dict(self.row, id="other")],
                        [{}], [{"id": "pod1"}], [{"name": controller.OWNER}]]
        for inventory in inventories:
            with self.subTest(inventory=inventory):
                api = Mock()
                api.listing.return_value = inventory
                with self.assertRaises(RuntimeError):
                    controller.cleanup(api)
                api.call.assert_not_called()
                self.assertFalse(self.receipt.exists())

    def test_transient_empty_reads_and_reappearance_do_not_end_cleanup(self):
        self.api.listing.side_effect = [[], [self.row], [], [self.row], [], RuntimeError("partial"), [], []]
        controller.cleanup(self.api)
        self.api.call.assert_called_once_with("/pods/pod1", "DELETE")
        self.assertEqual(self.api.listing.call_count, 8)
        receipt = json.loads(self.receipt.read_text())
        self.assertTrue(receipt["absent"] and receipt["delete_requested"])
        self.assertEqual((receipt["pod_id"], receipt["successive_absent_reads"]), ("pod1", 2))

    def test_already_absent_known_pod(self):
        self.api.listing.return_value = []
        controller.cleanup(self.api)
        self.assertEqual(self.api.listing.call_count, 2)
        self.api.call.assert_not_called()
        self.assertFalse(json.loads(self.receipt.read_text())["delete_requested"])

    def test_ambiguous_create_and_delete_persist_identity_before_request(self):
        del self.state["pod_id"]
        controller.save("allocation.json", self.state)
        self.api.listing.side_effect = [[], [], [dict(self.row, mounts={})], [self.row], [], []]

        def lost_delete(*args):
            saved = json.loads((self.folder / "allocation.json").read_text())
            self.assertEqual(saved["pod_id"], "pod1")
            raise RuntimeError("response lost")

        self.api.call.side_effect = lost_delete
        controller.cleanup(self.api)
        self.api.call.assert_called_once_with("/pods/pod1", "DELETE")
        self.assertEqual(self.api.listing.call_count, 6)
        self.assertEqual(json.loads(self.receipt.read_text())["pod_id"], "pod1")

    def test_empty_inventory_cannot_resolve_unknown_create(self):
        del self.state["pod_id"]
        controller.save("allocation.json", self.state)
        self.api.listing.return_value = []
        with self.assertRaisesRegex(RuntimeError, "unverified"):
            controller.cleanup(self.api)
        self.api.call.assert_not_called()
        self.assertFalse(self.receipt.exists())

    def test_persistent_pod_or_stale_allocation_cannot_pass(self):
        self.api.listing.return_value = [self.row]
        with self.assertRaisesRegex(RuntimeError, "unverified"):
            controller.cleanup(self.api)
        self.api.call.assert_called_once_with("/pods/pod1", "DELETE")
        for changes in (dict(owner="other"), dict(sha="b"*40), dict(image="other"), dict(pod_id="../bad")):
            controller.save("allocation.json", {**self.state, **changes})
            with self.assertRaisesRegex(RuntimeError, "identity"):
                controller.cleanup(Mock())
        self.assertFalse(self.receipt.exists())


class QwenProgressTests(unittest.TestCase):

    def test_matched_smoke_probe_uses_steps_three_to_eight_and_saves_rejections(self):
        from runpod.qwen.host_speed import REFERENCE_MS
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            for mode, reference in REFERENCE_MS.items():
                limit = reference * 1.5
                rows = [{"step": i, "ms": 9_000 if i in (1, 2, 6) else limit} for i in range(1, 9)]
                validate.check_smoke_speed(output, mode, rows)
                self.assertEqual(json.loads((output / "smoke-speed.json").read_text())["median_ms"], limit)
                for row in rows[2:]:
                    row["ms"] = limit + 1
                with self.assertRaisesRegex(RuntimeError, "Slow .* smoke steps"):
                    validate.check_smoke_speed(output, mode, rows)
                self.assertFalse(json.loads((output / "smoke-speed.json").read_text())["passed"])
                for bad in (rows[:-1], rows[::-1], rows[:-1] + [{"step": 8, "ms": float("nan")}]):
                    with self.assertRaises(ValueError):
                        validate.check_smoke_speed(output, mode, bad)

    def test_matched_work_estimate_includes_evaluation_and_remaining_lease(self):
        from runpod.qwen.host_speed import REFERENCE_MS, work_window
        # At reference speed the eight arms need 3200 s plus 300 s setup margin.
        fits = work_window(REFERENCE_MS, 4, 100, 3600)
        self.assertEqual(fits["estimated_work_seconds"], 3500)
        self.assertTrue(fits["passed"])
        self.assertFalse(work_window(REFERENCE_MS, 4, 101, 3600)["passed"])
        # Eight extra validation passes for the snapshots need 720 more seconds.
        dual = work_window(REFERENCE_MS, 4, 100, 4319, second_evaluation=True)
        self.assertEqual(dual["estimated_work_seconds"], 4220)
        self.assertFalse(dual["passed"])
        slower = dict(REFERENCE_MS, muon=REFERENCE_MS["muon"] * 1.4)
        self.assertFalse(work_window(slower, 4, 100, 3600)["passed"])
        for bad in ({}, dict(REFERENCE_MS, adamw=-1), dict(REFERENCE_MS, muon=float("nan"))):
            with self.assertRaises(ValueError):
                work_window(bad, 4, 100, 3600)

    def test_controller_uses_confirmed_rate_deadline_and_propagates_slow_smoke(self):
        observed = {"status": "running", "files": {}}
        controller.check_matched_capacity(observed, 5000)
        observed["files"]["smoke/work-window.json"] = {"text": json.dumps(
            {"checked_at": 1000, "estimated_work_seconds": 3500, "work_deadline": 5000, "passed": True})}
        controller.check_matched_capacity(observed, 4500)
        with self.assertRaisesRegex(RuntimeError, "confirmed allocation window"):
            controller.check_matched_capacity(observed, 4499)
        observed["status"] = "passed"
        controller.check_matched_capacity(observed, 4499)
        observed["files"]["smoke/adamw-42/smoke-speed.json"] = {"text": json.dumps(
            {"passed": False, "median_ms": 7104, "limit_ms": 1713})}
        with self.assertRaisesRegex(RuntimeError, "Slow adamw.*7104"):
            controller.check_matched_capacity(observed, 5000)

    def test_running_snapshot_survives_partial_utf8_and_captures_completed_arm(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(worker, "root", Path(temp)), patch.dict(
                os.environ, MUON_SOURCE_COMMIT="commit", RUNPOD_POD_ID="pod"):
            root = Path(temp)
            write_json(root / "performance/adamw-42/progress.json", {"step": 20})
            (root / "performance.log").write_bytes("€".encode() + b"x" * 4999)
            write_json(root / "performance/adamw-42/checkpoints/private.json", {})
            def snapshot():
                return json.loads(worker.collect("performance", "running"))
            first = snapshot()
            self.assertEqual(set(first["files"]), {"performance.log", "performance/adamw-42/progress.json"})
            record = first["files"]["performance.log"]
            self.assertIn("\ufffd", record["text"])
            self.assertEqual(hashlib.sha256(record["text"].encode()).hexdigest(), record["sha256"])
            write_json(root / "performance/adamw-42/result.json", {"global_steps": 200})
            second = snapshot()
            self.assertEqual(second["status"], "running")
            self.assertIn("performance/adamw-42/result.json", second["files"])

    def test_one_pair_is_not_a_three_seed_result(self):
        self.assertEqual(profile("smoke", "all"), profile("smoke", "seed-42"))
        cfg = profile("performance", "all")
        self.assertEqual(cfg["seeds"], [42, 43, 44])
        self.assertEqual(profile("performance", "seed-42"), dict(cfg, seeds=[42]))
        self.assertEqual(profile("performance", "seeds-43-44"), dict(cfg, seeds=[43, 44], muon_first=True))
        with self.assertRaises(ValueError):
            profile("performance", "invalid")

    def test_sweep_locks_validation_winner_before_confirmation(self):
        rows = {}
        for stage, rate in SCREEN_RATES.items():
            cfg = sweep_profile(stage)
            self.assertEqual(cfg["eval_splits"], ["validation"])
            modes = cfg.get("modes", ["adamw", "muon"])
            self.assertEqual(modes, ["adamw", "muon"] if rate == .02 else ["muon"])
            self.assertEqual((cfg["seeds"], cfg["max_steps"]), ([42], 200))
            rows[f"{stage}/muon-42/result.json"] = {
                "status": "passed", "config": cfg, "validation": {"eval_f1": .8, "eval_loss": .5}}
        self.assertEqual(select_rate(rows.__getitem__), .002)
        medium = rows["screen-006/muon-42/result.json"]
        medium["validation"]["eval_loss"] = .4
        self.assertEqual(select_rate(rows.__getitem__), .006)
        control = rows["screen-020/muon-42/result.json"]
        control["validation"]["eval_f1"] = .81
        chosen = select_rate(rows.__getitem__)
        self.assertEqual(chosen, .02)
        confirm = sweep_profile("confirmation", chosen)
        self.assertEqual((confirm["seeds"], confirm["eval_splits"], confirm["muon_lr"]),
                         ([43, 44], ["validation", "test"], chosen))
        control["test"] = {}
        with self.assertRaises(ValueError):
            select_rate(rows.__getitem__)

    def test_2b_model_pin_scope_order_and_fixed_recipe(self):
        from profiles import TWO_B, stages_for
        self.assertEqual(stages_for("2b-smoke"), ("smoke",))
        full = profile("performance", "2b-all")
        smoke = profile("smoke", "2b-smoke")
        self.assertEqual(full["model"], TWO_B)
        self.assertEqual(full["model_revision"], "15852e8c16360a2fea060d615a32b45270f8a8fc")
        self.assertEqual(full["seeds"], [42, 43, 44])
        self.assertEqual((smoke["max_steps"], smoke["checkpoint_step"], full["max_steps"]), (12, 6, 200))
        for cfg in (smoke, full):
            self.assertEqual((cfg["batch_size"], cfg["max_length"], cfg["gradient_accumulation_steps"]),
                             (8, 512, 1))
            self.assertEqual((cfg["muon_lr"], cfg["learning_rate"], cfg["expected_lora_matrices"]),
                             (.002, .0002, 48))
        self.assertEqual(full["eval_splits"], ["validation", "test"])
        self.assertTrue(full["save_predictions"])
        for seed in full["seeds"]:
            scope = f"2b-seed-{seed}"
            self.assertEqual(stages_for(scope), ("smoke", "performance"))
            self.assertEqual(profile("performance", scope), dict(full, seeds=[seed], muon_first=seed == 43))
        for scope, seeds in (("2b-seeds-45-47", [45, 46, 47]), ("2b-seeds-48-50", [48, 49, 50])):
            self.assertEqual(profile("performance", scope), dict(full, seeds=seeds, muon_first=seeds[0] == 45))
            self.assertEqual(profile("smoke", scope), smoke)
        self.assertNotIn("save_predictions", profile("performance", "all"))
        self.assertEqual(profile("performance", "all")["muon_lr"], .02)

    def test_paired_prediction_evidence_checks_identity_and_metrics(self):
        examples = [[7, 0], [5, 0], [8, 1], [2, 2]]
        predictions = [[7, 0, 0], [5, 0, 1], [8, 1, 1], [2, 2, 2]]
        metrics = {"eval_accuracy": .75, "eval_f1": .75}
        controller.verify_predictions(examples, predictions, metrics, 4)
        for bad in (predictions[::-1], predictions[:-1], [*predictions[:-1], [2, 2, 4]],
                    [*predictions[:-1], [2, 2, 1]]):
            with self.assertRaises(ValueError):
                controller.verify_predictions(examples, bad, metrics, 4)

    def test_split_suite_keeps_the_original_arm_order(self):
        def order(scope):
            seen = []
            def finish_arm(cmd, **kwargs):
                mode = cmd[cmd.index("--mode") + 1]
                seed = int(cmd[cmd.index("--seed") + 1])
                seen.append((seed, mode))
                write_json(Path(cmd[-1]) / "result.json",
                           {"timing": {"mean_ms": 1, "examples_per_second": 1},
                            "step_budget": {"outcome": "reached"}, "global_steps": 170,
                            "test": {"eval_accuracy": 1, "eval_f1": 1},
                            "validation": {"eval_accuracy": 1, "eval_f1": 1},
                            "peak_cuda": {"train": {"allocated_mib": 1}}, "performance_eligible": True})
            with tempfile.TemporaryDirectory() as tmp:
                config = Path(tmp) / "config.json"
                write_json(config, profile("performance", scope))
                with patch.object(validate, "preflight", return_value={}), patch.object(
                        validate, "command_output", return_value=""), patch.object(
                        validate, "prepare_data", side_effect=lambda cfg, out: cfg), patch.object(
                        validate.subprocess, "Popen"), patch.object(validate.subprocess, "run", side_effect=finish_arm):
                    validate.suite(config, Path(tmp) / "suite")
            return seen

        full = [(42, "adamw"), (42, "muon"), (43, "muon"), (43, "adamw"), (44, "adamw"), (44, "muon")]
        self.assertEqual(order("all"), full)
        self.assertEqual(order("seed-42") + order("seeds-43-44"), full)
        self.assertEqual(order("2b-seeds-45-47") + order("2b-seeds-48-50"),
                         [(s, mode) for s in range(45, 51)
                          for mode in (("muon", "adamw") if s % 2 else ("adamw", "muon"))])

        self.assertEqual(order(MATCHED_FIXED), order(EQUAL_TIME))
        self.assertEqual(order(EQUAL_TIME), [(s, m) for s in (51, 52, 53, 54)
                         for m in (("muon", "adamw") if s % 2 else ("adamw", "muon"))])
        self.assertEqual(order(DUAL_REPLICATION), [(s, m) for s in range(59, 63)
                         for m in (("muon", "adamw") if s % 2 else ("adamw", "muon"))])

    def test_replication_changes_only_the_four_seeds(self):
        original = profile("performance", DUAL)
        self.assertEqual(original["seeds"], [55, 56, 57, 58])
        self.assertEqual((original["snapshot_seconds"], original["max_steps"], original["skip_steps"]),
                         (180, 200, 0))
        self.assertEqual(profile("performance", DUAL_REPLICATION), dict(original, seeds=[59, 60, 61, 62]))
        self.assertEqual(stages_for(DUAL_REPLICATION), ("smoke", "performance"))
        self.assertIn(DUAL_REPLICATION, validate.DUAL_SCOPES)
        self.assertIn(DUAL_REPLICATION, controller.PROBED_SCOPES)
        self.assertIn(DUAL_REPLICATION, worker.WEIGHT_SCOPES)
        workflow = (ROOT / ".github/workflows/qwen-gpu.yml").read_text()
        self.assertIn(DUAL_REPLICATION, next(line for line in workflow.splitlines() if "options:" in line))
        self.assertIn(f"inputs.scope == '{DUAL_REPLICATION}' && 85", workflow)
        self.assertIn(f"inputs.scope == '{DUAL_REPLICATION}'", workflow.split("path: qwen-evidence/")[1])

    def test_matched_budget_scopes(self):
        timed = profile("performance", EQUAL_TIME)
        self.assertEqual(timed.pop("step_budget_seconds"), 180)
        self.assertEqual(profile("performance", MATCHED_FIXED), timed)
        for scope in (MATCHED_FIXED, EQUAL_TIME, DUAL, DUAL_REPLICATION):
            self.assertEqual(profile("smoke", scope), profile("smoke", "2b-all"))
            self.assertEqual(controller.allocation_minutes(3, .89, scope), 85)
            self.assertEqual(controller.allocation_minutes(3, 2, scope), 55)
            with self.assertRaises(ValueError):
                controller.allocation_minutes(3.01, .89, scope)

    def test_remaining_budget_reserves_cleanup_and_extras(self):
        for rate, expected in ((.89, 105), (1.39, 95), (2., 64)):
            minutes = controller.allocation_minutes(3.33, rate)
            self.assertEqual(minutes, expected)
            self.assertLessEqual(1 + (minutes + 5) * rate / 60, 3.33)
        for remaining, rate in ((1.01, 2), (5.01, .89), (float("nan"), 1), (3.33, 2.01)):
            with self.assertRaises(ValueError):
                controller.allocation_minutes(remaining, rate)
