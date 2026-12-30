"""Synthetic controller and scoring fixtures. No network or CUDA needed."""
import base64
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_study import write_run

import graph_race as race
import pod
import pod_worker
import speedrun
import speedrun_graph as diag
from protocol import HERE, P, fingerprint

SHA = "a" * 40


def save_rows(path, meta, rows):
    raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
    (path / "eval.jsonl").write_bytes(raw)
    meta["eval_sha256"] = hashlib.sha256(raw).hexdigest()
    (path / "run.json").write_text(json.dumps(meta))


class GraphRace(unittest.TestCase):
    def test_plan(self):
        blocks = list(race.blocks(race.FULL))
        self.assertEqual([s for _, s, _ in blocks], [42, 789, 1011, 1213, 1415])
        self.assertEqual(len(race.paths(race.FULL)), 15)
        self.assertEqual(sum(len(c) * speedrun.steps(p, s) for p, s, c in blocks), 14460)
        self.assertEqual(sum(len(c) * (1 + speedrun.steps(p, s) // 20) for p, s, c in blocks), 738)
        for col in zip(*(c for _, _, c in blocks[1:4])):
            self.assertCountEqual(col, (race.A, race.M, race.G))
        self.assertEqual(race.execution("speed-cpu", 42, 2, "muon"), "static")
        self.assertNotIn(race.CPU, pod.GPU_STAGES)
        self.assertIn(race.FULL, pod.GPU_STAGES)
        for slot, arm in ((-1, "muon"), (2, "adamw"), (3, "adamw")):
            with self.assertRaises(ValueError):
                race.execution("speed-confirm", 789, slot, arm)
        with self.assertRaises(ValueError):
            race.check_inputs("speed-confirm", 789, diag.PLANS[diag.GPU]["manifest_sha256"],
                              "0" * 64, {"uuid": "unit", "name": pod.GPU})

    def test_unrounded_threshold_and_no_dropped_seeds(self):
        def cell(t):
            return {"first_hit": dict(status="reached", seconds=t, wall_s=t + 5, previous_s=t - 1)}
        records = [dict(seed=s, cells={race.A: cell(100), race.M: cell(50), race.G: cell(10.57001)})
                   for s in speedrun.CONFIG["confirmation_seeds"]]
        with self.assertRaisesRegex(ValueError, "four paired"):
            race.score(records[:3])
        self.assertEqual(race.score(records)["status"], "below_goal")
        records[0]["cells"][race.G] = cell(10.)
        self.assertEqual(race.score(records)["status"], "goal_reached")
        records[-1]["cells"][race.M]["first_hit"] = dict(status="right_censored")
        result = race.score(records)
        self.assertEqual(result["status"], "incomplete")
        self.assertIsNone(result["comparisons"]["graph_path"]["score_pct"])
        self.assertEqual(len(result["comparisons"]["optimizer"]["pairs"]), 4)


class Transfer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = self.base = Path(tmp.name)
        self.root = base / "results"
        self.root.mkdir()
        (base / "cache").mkdir()
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps(dict(kind="official", dataset_revision=P["dataset_revision"],
            dataset_sha256=P["dataset_sha256"], sequence_length=P["sequence_length"], model_revision=P["model_revision"],
            protocol_sha256=fingerprint(P), splits=json.loads((HERE / "configs/splits.json").read_text()))))
        shutil.copy(manifest, base / "cache")
        self.enterContext(patch.object(pod, "OUT", base / "controller"))
        pod.OUT.mkdir()
        self.enterContext(patch.dict(diag.PLANS[diag.GPU], manifest_sha256=race.digest(manifest)))
        for block, (phase, seed, cells) in zip(race.PLAN["blocks"], race.blocks(race.FULL), strict=True):
            for slot, cell in enumerate(cells):
                path = self.root / phase / str(seed) / cell
                arm = cell.split("-")[1]
                steps = speedrun.steps(phase, seed)
                write_run(path, phase, arm, speedrun.PLAN["rates"][arm], seed, slope=.006,
                          p=speedrun.CONFIG | {"max_updates": steps}, manifest_hash=race.digest(manifest))
                meta, rows = race.read_run(path)
                mode = race.execution(phase, seed, slot, arm)
                detail = dict(slot=slot, mode=mode)
                if mode == "graph":
                    probes = [dict(batch=i, native_ce=7., candidate_ce=7., native_l2=1., delta_l2=0.,
                                   parameters=diag.PARAMETERS) for i in (0, 1, 0, 0)] if seed == 42 else []
                    detail.update(capture_ms=39., probes=probes, training_replays=steps - 4, probe_replays=len(probes))
                for r in rows:
                    r.update(input_positions=r["step"] * 8192, training_replays=max(0, r["step"]-4) if cell == race.G else 0)
                    if cell == race.G:
                        r["train_s"] *= .5
                        r["wall_s"] *= .6
                meta["gpu"]["memory_bytes"] = 1000000
                meta["versions"] = dict(torch="2.9.0+cu128", cuda="12.8", transformers="5.10.1", numpy="2.2.6")
                meta.update(layout="fixed", git_sha=SHA, initial_sha256="1"*64, final_sha256="2"*64,
                            protocol_sha256=fingerprint(speedrun.CONFIG), order_sha256=block["order_sha256"],
                            graph_race=detail, input_positions=rows[-1]["input_positions"],
                            code_hashes={n: race.digest(HERE / n) for n in race.SOURCES})
                save_rows(path, meta, rows)
            counts = json.dumps([[r["train_tokens"], r["val_tokens"]] for r in rows]).encode()
            self.enterContext(patch.dict(block, counts_sha256=hashlib.sha256(counts).hexdigest()))
        self.summary = race.summarize(self.root, race.FULL, SHA)
        (self.root / "speedrun.json").write_text(json.dumps(self.summary))
        self.cell = self.root / "speed-confirm/789/graph-muon"

    def test_complete_and_incremental(self):
        self.assertEqual(race.verify(self.root, race.FULL, SHA), self.summary)
        self.assertIsNone(self.summary["checks"]["cells"][race.G]["first_hit"])
        hit = self.summary["confirmations"][0]["cells"][race.G]["first_hit"]
        self.assertEqual((hit["previous_update"], hit["update"]), (940, 960))
        self.assertAlmostEqual(self.summary["comparisons"]["overall"]["score_pct"], 64.)
        self.assertAlmostEqual(self.summary["comparisons"]["graph_path"]["wall_mean_pct"], 40.)
        receipt = self.cell / "run.json"
        receipt.rename(self.cell / "run.tmp")
        partial = dict(pod_worker.completed_files(self.base, 0, race.FULL), stage=race.FULL, commit=SHA)
        self.assertEqual(pod.receive_progress(partial, 0, SHA, race.FULL), 5)
        self.assertFalse((pod.OUT / "partial/speedrun.json").exists())
        with self.assertRaises(ValueError):
            race.verify(self.root, race.FULL, SHA)
        (self.cell / "run.tmp").rename(receipt)
        files = {}
        for p in self.root.rglob("*"):
            if p.is_file():
                files[p.relative_to(self.root).as_posix()] = dict(
                    data=base64.b64encode(p.read_bytes()).decode(), sha256=race.digest(p))
        pod.receive({"files": files}, race.FULL, SHA)
        self.assertEqual(len(json.loads((pod.OUT / "checksums.json").read_text())), 32)
        self.assertFalse((pod.OUT / "partial").exists())

    def test_reject_fallback_bad_capture_and_changed_trace(self):
        for key, bad in (("mode", "native"), ("slot", 1), ("training_replays", 1195),
                         ("capture_ms", 0), ("capture_ms", 1e6), ("probes", [{}])):
            with self.subTest(key=key):
                meta, rows = race.read_run(self.cell)
                meta["graph_race"][key] = bad
                with self.assertRaises(ValueError):
                    race.check_execution(meta, rows, race.G, 2)
        meta, rows = race.read_run(self.cell)
        rows[3]["training_replays"] -= 1
        save_rows(self.cell, meta, rows)
        with self.assertRaisesRegex(ValueError, "replays"):
            race.summarize(self.root, race.FULL, SHA)

    def test_reject_changed_gpu_or_summary(self):
        with self.assertRaisesRegex(ValueError, "source"):
            race.verify(self.root, race.FULL, "b" * 40)
        (self.root / "speedrun.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "reproduce"):
            race.verify(self.root, race.FULL, SHA)
        for cell in (race.A, race.M, race.G):
            dest = self.cell.parent / cell
            meta, rows = race.read_run(dest)
            meta["gpu"]["uuid"] = "another"
            save_rows(dest, meta, rows)
        with self.assertRaisesRegex(ValueError, "Environment"):
            race.summarize(self.root, race.FULL, SHA)

    def test_reject_failed_pre_clip_gate(self):
        path = self.root / "speed-smoke/42/graph-muon"
        meta, rows = race.read_run(path)
        meta["graph_race"]["probes"][3]["delta_l2"] = .1
        save_rows(path, meta, rows)
        with self.assertRaisesRegex(ValueError, "gradient"):
            race.summarize(self.root, race.FULL, SHA)


class Budget(unittest.TestCase):
    def test_independent_headroom_covers_full_duration_and_validates_rows(self):
        from datetime import datetime, timezone
        from unittest.mock import Mock

        import graph_budget

        now = datetime(2026, 6, 3, 12, tzinfo=timezone.utc)
        query = dict(startTime="2026-06-01T00:00:00Z", endTime="2026-06-04T00:00:00Z", bucketSize="day")
        row = dict(startTime="2026-06-02T00:00:00Z", endTime="2026-06-03T00:00:00Z", totalAmount=493)
        history = dict(metadata=dict(query=query, totals=dict(totalAmount=493), recordCount=1), records=[row])
        api = Mock()
        data = {"/billing/balance": {"balanceAmount": 5}, "/account/limits": {"spendRate": {"current": 1}},
                "/billing?bucketSize=day&lastN=3": history}
        api.call.side_effect = data.__getitem__
        with patch.object(graph_budget, "datetime", wraps=datetime) as clock:
            clock.now.return_value = now
            self.assertEqual(graph_budget.verify_headroom(api, 4., 150),
                             dict(rest_headroom_sufficient=True, projection_minutes=150))
            for obj, change in ((data["/account/limits"], {"spendRate": {"current": 2}}),
                                (data["/billing/balance"], {"balanceAmount": 3}),
                                (history, {"pagination": {"hasNextPage": True}}),
                                (history["metadata"], {"recordCount": 2}), (row, {"totalAmount": True}),
                                (row, {"totalAmount": 30}), (query, {"endTime": "2026-06-03T00:00:00Z"})):
                with patch.dict(obj, change), self.assertRaisesRegex(RuntimeError, "headroom"):
                    graph_budget.verify_headroom(api, 4., 150)

    def test_rest_rejection_precedes_creation(self):
        env = dict(GITHUB_REPOSITORY=pod.REPOSITORY, GITHUB_SHA=SHA, GITHUB_RUN_ID="123",
                   GITHUB_RUN_ATTEMPT="1", GITHUB_REF="refs/heads/main", MINIMIND_USD="4",
                   MINIMIND_MINUTES="150", MINIMIND_CONFIRM_PAID="true", MINIMIND_STAGE=race.FULL)
        with (tempfile.TemporaryDirectory() as tmp, patch.object(pod, "OUT", Path(tmp)),
              patch.dict(pod.os.environ, env), patch.object(pod, "Runpod"),
              patch.object(pod, "preflight", return_value=dict(total_usd=4, total_minutes=150, budget={})),
              patch("graph_budget.verify_headroom", side_effect=RuntimeError("headroom")),
              patch.object(pod, "launch") as launch, patch.object(sys, "argv", ["pod.py", "launch"])):
            with self.assertRaisesRegex(RuntimeError, "headroom"):
                pod.main()
            launch.assert_not_called()
