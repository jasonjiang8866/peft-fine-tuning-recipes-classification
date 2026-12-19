"""The smoke and simulated receipts below never qualify as measured GPU results."""
import base64
import hashlib
import json
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_study import write_run

import pod
import run
import speedrun as race
from speedrun_baseline import replay


class PlanTests(unittest.TestCase):
    def test_frozen_history_and_budget(self):
        data = replay()
        self.assertAlmostEqual(data["score_pct"], 40.20536824)
        self.assertAlmostEqual(data["signed_median_pct"], 40.53562422)
        self.assertAlmostEqual(data["mean_valid_fraction"], .444518725)
        self.assertAlmostEqual(data["required_constant_ms_per_step"], 24.24790934)
        self.assertEqual([r["last_observed_step"] for r in data["pairs"]], [80] * 4)
        self.assertEqual([r["muon_steps"] for r in data["pairs"]], [520] * 4)

    def test_order_balanced_and_cpu_never_billable(self):
        orders = [cells for phase, _, cells in race.blocks(race.FULL) if phase == "speed-confirm"]
        for position in zip(*orders):
            self.assertCountEqual(position, race.CELLS)
        self.assertEqual(len(race.paths(race.FULL)), 20)
        self.assertEqual(len(race.paths(race.SMOKE)), 4)
        self.assertNotIn(race.CPU, pod.GPU_STAGES)
        self.assertEqual(race.CONFIG["max_updates"], 1600)
        self.assertEqual(race.PLAN["stop_after"], 1200)

    def test_signed_values_floor_and_censoring(self):
        def row(seed, seconds):
            def cell(t):
                return dict(first_hit=dict(status="reached", seconds=t, wall_s=t + 2, previous_s=t - 1))
            return dict(seed=seed, cells={"a": cell(10.), "b": cell(seconds)})
        rows = [row(1, 12.), row(2, 5.)]
        comparison = race.comparison(rows, "a", "b")
        self.assertAlmostEqual(comparison["score_pct"], 25.)
        self.assertAlmostEqual(comparison["signed_mean_pct"], 15.)
        self.assertAlmostEqual(comparison["wall_mean_pct"], 12.5)
        rows[0]["cells"]["b"]["first_hit"] = {"status": "right_censored"}
        self.assertIsNone(race.comparison(rows, "a", "b")["score_pct"])


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name)
        self.root = self.dest / "worker"
        p = pod.P
        self.manifest = json.dumps(dict(kind="official", dataset_revision=p["dataset_revision"],
            dataset_sha256=p["dataset_sha256"], sequence_length=p["sequence_length"], model_revision=p["model_revision"],
            protocol_sha256=pod.fingerprint(p), splits=json.loads((race.HERE / "configs/splits.json").read_text()))).encode()
        self.manifest_sha = hashlib.sha256(self.manifest).hexdigest()

    def simulate(self, cmd, check):
        self.assertTrue(check)
        args = dict(zip(cmd[2::2], cmd[3::2], strict=True))
        arm, layout, phase = (args[key] for key in ("--arm", "--layout", "--phase"))
        seed = int(args["--seed"])
        path = Path(args["--output"])
        steps = race.steps(phase, seed)
        write_run(path, phase, arm, race.PLAN["rates"][arm], seed, slope=.006,
                  p=race.CONFIG | {"max_updates": steps}, manifest_hash=self.manifest_sha)
        meta = json.loads((path / "run.json").read_text())
        raw = []
        for line in (path / "eval.jsonl").read_text().splitlines():
            row = json.loads(line)
            row["input_positions"] = row["step"] * (8192 if layout == "fixed" else 4608)
            for key in ("train_s", "wall_s"):
                row[key] *= 1. if layout == "fixed" else .75
            raw.append(json.dumps(row) + "\n")
        trace = "".join(raw).encode()
        (path / "eval.jsonl").write_bytes(trace)
        meta.update(layout=layout, final_sha256="end", protocol_sha256=pod.fingerprint(race.CONFIG),
                    input_positions=row["input_positions"], eval_sha256=hashlib.sha256(trace).hexdigest())
        meta["code_hashes"]["configs/speedrun.json"] = hashlib.sha256((race.HERE / "configs/speedrun.json").read_bytes()).hexdigest()
        if phase == "speed-smoke":
            meta["smoke_ms"] = dict(samples=16, input_forward_backward=1., clip_optimizer=2.)
        (path / "run.json").write_text(json.dumps(meta))

    def prepare(self, stage):
        with patch.object(race.subprocess, "run", side_effect=self.simulate):
            run.run_stage(stage, self.dest, self.root)
        (self.root / "manifest.json").write_bytes(self.manifest)
        files = {}
        for path in self.root.rglob("*"):
            if path.is_file():
                data = path.read_bytes()
                files[str(path.relative_to(self.root))] = dict(data=base64.b64encode(data).decode(),
                                                              sha256=hashlib.sha256(data).hexdigest())
        return files

    def test_full_replay_and_controller_transfer(self):
        files = self.prepare(race.FULL)
        self.assertEqual(len(files), 42)
        self.assertLess(len(json.dumps(files)), 4_000_000)
        summary = race.summarize(self.root, race.FULL)
        self.assertEqual(summary["status"], "below_goal")
        self.assertAlmostEqual(summary["comparisons"]["overall"]["score_pct"], 46.)
        self.assertAlmostEqual(summary["comparisons"]["layout_muon"]["signed_mean_pct"], 25.)
        self.assertIsNone(summary["checks"]["cells"]["fixed-muon"]["first_hit"])
        with patch.object(pod, "OUT", self.dest):
            pod.receive({"files": files}, race.FULL, "fixture")
            self.assertEqual(len(json.loads((self.dest / "checksums.json").read_text())), 42)
        name = self.root / "speed-confirm/1213/grouped-muon/run.json"
        original = json.loads(name.read_text())
        for change in ({"layout": "fixed"}, {"seed": 789}, {"initial_sha256": "other"},
                       {"order_sha256": "wrong"}, {"input_positions": 0}, {"matrix_lr": .02},
                       {"gpu": {"uuid": "moved", "name": pod.GPU}}, {"split": "tune"}, {"smoke_ms": {}}):
            with self.subTest(change=change):
                name.write_text(json.dumps(original | change))
                with self.assertRaises(ValueError):
                    race.summarize(self.root, race.FULL)
        name.write_text(json.dumps(original))
        trace = name.parent / "eval.jsonl"
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        for row in rows:
            row["val_loss"] = max(5., row["val_loss"])
        trace.write_text("".join(json.dumps(r) + "\n" for r in rows))
        name.write_text(json.dumps(original | {"eval_sha256": hashlib.sha256(trace.read_bytes()).hexdigest()}))
        summary = race.summarize(self.root, race.FULL)
        self.assertEqual(summary["status"], "incomplete")
        self.assertIsNone(summary["comparisons"]["overall"]["score_pct"])

    def test_smoke_cannot_score_or_masquerade_as_full(self):
        files = self.prepare(race.SMOKE)
        self.assertEqual(race.summarize(self.root, race.SMOKE)["status"], "unscored")
        with patch.object(pod, "OUT", self.dest):
            with self.assertRaisesRegex(ValueError, "missing evidence"):
                pod.receive({"files": files}, race.FULL, "fixture")
        with patch.object(pod, "OUT", self.dest / "receipt"):
            pod.OUT.mkdir()
            files["speedrun.json"] = dict(data=base64.b64encode(b"{}").decode(), sha256=hashlib.sha256(b"{}").hexdigest())
            with self.assertRaisesRegex(ValueError, "does not reproduce"):
                pod.receive({"files": files}, race.SMOKE, "fixture")


@unittest.skipUnless(os.environ.get("MINIMIND_TEST_CACHE"), "Needs the pinned CPU environment")
class LayoutTests(unittest.TestCase):
    def test_stable_groups_never_cross_updates_or_drop_masked_prefixes(self):
        import numpy as np

        import train
        raw = np.zeros((4, 32), dtype="<u2")
        for i, n in enumerate([32, 5, 19, 5]):
            raw[i, :n] = [1] + [i + 3] * (n - 2) + [2]
        raw[2, 3:18] = 0
        short, long = train.grouped_batches(raw, 2)
        self.assertEqual((short.shape, long.shape), ((2, 8), (2, 32)))
        np.testing.assert_array_equal(short, raw[[1, 3], :8])
        np.testing.assert_array_equal(long, raw[[2, 0]])
        raw[0, 1:] = 0
        with self.assertRaises(ValueError):
            list(train.grouped_batches(raw, 2))

    def test_rate_and_profile_cannot_be_overridden(self):
        import train
        args = Namespace(arm="adamw", phase="speed-confirm", seed=789, layout="grouped", matrix_lr=None)
        self.assertEqual(train.profile(args, race.CONFIG), (.000125, 1200))
        with self.assertRaises(ValueError):
            train.profile(args)
        args.matrix_lr = .001
        with self.assertRaises(ValueError):
            train.profile(args, race.CONFIG)
        args.phase = "confirm"
        with self.assertRaises(ValueError):
            train.profile(args, race.CONFIG)
