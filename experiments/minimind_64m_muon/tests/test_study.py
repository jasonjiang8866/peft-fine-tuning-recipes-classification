"""Exercise the full reporting entry point without treating fabricated times as evidence."""
import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pod
import report
import run
from protocol import HERE, P, STUDIES, expected_parameters, fingerprint


def write_run(path, phase, arm, rate, seed, slope=0.01, p=P, manifest_hash="dataset"):
    steps = {"smoke": p["smoke_updates"], "screen": p["screen_updates"]}.get(phase, p["max_updates"])
    cadence = p["eval_every"]
    rows = []
    for step in range(0, steps + 1, cadence):
        sec = step * (1.25 if arm == "adamw" else 0.9)
        rows.append(dict(step=step, train_s=sec, wall_s=sec * 1.05,
                         val_loss=10 - step * slope, val_tokens=1000, train_tokens=step * 2000))
    raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
    path.mkdir(parents=True, exist_ok=True)
    (path / "eval.jsonl").write_bytes(raw)
    aux = dict(lr=p["aux_lr"], weight_decay=p["weight_decay"], decoupled_weight_decay=True)
    matrix = dict(aux, lr=rate) if arm == "adamw" else dict(lr=rate, weight_decay=p["weight_decay"], ns_steps=5)
    meta = dict(phase=phase, arm=arm, seed=seed, updates=steps, eval_every=cadence, matrix_lr=rate,
                optimizer_settings=[matrix, aux],
                data_kind="official", device="cuda", dtype="bf16-autocast-fp32-weights", sdpa="FLASH_ATTENTION",
                gpu={"uuid": "fixture", "name": pod.GPU},
                versions={}, git_sha="fixture", code_hashes={}, manifest_sha256=manifest_hash, protocol_sha256=fingerprint(p),
                initial_sha256=f"weights-{seed}", order_sha256=f"order-{seed}", model_revision=p["model_revision"],
                split="tune" if phase == "screen" else "eval", batch=16, microbatch=4, sequence_length=512,
                parameters=list(expected_parameters(p).values()), val_documents=512,
                valid_training_tokens=rows[-1]["train_tokens"],
                peak_vram_bytes=1000, eval_sha256=hashlib.sha256(raw).hexdigest())
    (path / "run.json").write_text(json.dumps(meta))


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        p = report.P
        for arm in report.ARMS:
            for rate in p[arm + "_rates"]:
                write_run(self.root / "screen" / report.screen_name(arm, rate), "screen", arm, rate, p["screen_seed"])
        self.rates, hashes = report.freeze(self.root)
        write_run(self.root / "reference", "reference", "adamw", self.rates["adamw"], p["reference_seed"])
        lock = report.reference_lock(self.root, self.rates, hashes)
        (self.root / "frozen.json").write_text(json.dumps(lock))
        for seed in p["confirmation_seeds"]:
            for arm in report.ARMS:
                write_run(self.root / "confirm" / f"{arm}-{seed}", "confirm", arm, self.rates[arm], seed)

    def test_reproducible_table_plot_and_positive_direction(self):
        self.assertEqual(report.report(self.root), "scale_up")
        summary = json.loads((self.root / "report.json").read_text())
        self.assertAlmostEqual(summary["median_saving_pct"], 28)
        self.assertEqual(len((self.root / "paired.csv").read_text().splitlines()), 7)
        self.assertTrue((self.root / "validation-loss.png").read_bytes().startswith(b"\x89PNG"))

    def test_censored_pair_survives_without_percentage(self):
        write_run(self.root / "confirm/muon-42", "confirm", "muon", self.rates["muon"], 42, slope=.001)
        result, _ = report.summarize(self.root)
        self.assertEqual(result["decision"], "incomplete")
        self.assertIsNone(result["median_saving_pct"])
        self.assertEqual(result["pairs"][0]["muon"]["primary"]["status"], "right_censored")

    def test_optimizer_lr_must_match_reported_value(self):
        path = self.root / "confirm/muon-42/run.json"
        meta = json.loads(path.read_text())
        meta["optimizer_settings"][0]["lr"] *= 2
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "Optimizer settings"):
            report.summarize(self.root)

    def test_swapped_initial_weights_and_changed_target_rejected(self):
        path = self.root / "confirm/muon-42/run.json"
        original = path.read_text()
        meta = json.loads(original)
        meta["initial_sha256"] = "other"
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "Incompatible paired"):
            report.summarize(self.root)
        path.write_text(original)
        lock = self.root / "frozen.json"
        frozen = json.loads(lock.read_text())
        frozen["targets"]["400"] += .123
        lock.write_text(json.dumps(frozen))
        with self.assertRaisesRegex(ValueError, "Frozen targets"):
            report.summarize(self.root)


class ExtendedTests(unittest.TestCase):
    def test_separate_protocol_and_balanced_budget(self):
        p = STUDIES["extended"]
        self.assertEqual(fingerprint(P), "97576a79c40754e6c10e496af86848bbc3c439f14c99fab1a5808d485b45ca77")
        self.assertNotEqual(fingerprint(p), fingerprint(P))
        self.assertEqual((P["max_updates"], p["max_updates"], p["primary_update"]), (800, 1600, 1000))
        seeds = [p["screen_seed"], p["reference_seed"], *p["confirmation_seeds"]]
        self.assertEqual(len(set(seeds)), 6)
        self.assertFalse(set(seeds) & {P["screen_seed"], P["reference_seed"], *P["confirmation_seeds"]})
        self.assertEqual(p["prior_target"], 5.378384489898335)
        for arm in report.ARMS:
            grid = p[arm + "_rates"]
            self.assertEqual(len(set(grid)), 5)
            self.assertTrue(set(P[arm + "_rates"]) < set(grid))
        self.assertLess(min(p["adamw_rates"]), min(P["adamw_rates"]))
        self.assertGreater(max(p["muon_rates"]), max(P["muon_rates"]))

    def test_dense115m_only_changes_depth_and_historical_target(self):
        p = STUDIES["dense115m"]
        self.assertEqual(p, STUDIES["extended"] | {"num_hidden_layers": 15, "prior_target": 4.264989807875573})
        self.assertEqual(fingerprint(STUDIES["extended"]),
                         "592f886859ebac85250a7d3b1d4085757e4faeced7d76936d87bcfbbf8287309")
        self.assertEqual(fingerprint(p), "b15b56a0a8911b7237f6a1b52a928e1f7800a5ae3dc26b4306587a56c2f8e7ac")
        self.assertEqual(pod.GPU_STAGES["smoke-115m"], "dense115m")
        self.assertEqual(run.CPU_STAGES["cpu-check-115m"], "dense115m")
        self.assertNotIn("cpu-check-115m", pod.GPU_STAGES)

    def test_full_plan_freeze_transfer_and_censoring(self):
        for stage in ("extended", "dense115m"):
            with self.subTest(stage=stage):
                self.exercise_study(stage)

    def exercise_study(self, stage):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        dest = Path(tmp.name)
        root = dest / "out"
        p = STUDIES[stage]
        manifest = dict(kind="official", dataset_revision=P["dataset_revision"], dataset_sha256=P["dataset_sha256"],
                        sequence_length=P["sequence_length"], model_revision=P["model_revision"],
                        protocol_sha256=fingerprint(P), splits=json.loads((HERE / "configs/splits.json").read_text()))
        raw = json.dumps(manifest).encode()
        digest = hashlib.sha256(raw).hexdigest()
        order = []

        def fake_train(cmd, check):
            self.assertTrue(check)
            params = dict(zip(cmd[2::2], cmd[3::2], strict=True))
            self.assertEqual(params["--protocol"], stage)
            phase, arm = params["--phase"], params["--arm"]
            seed = int(params["--seed"])
            order.append((phase, arm, seed))
            if phase == "confirm":
                self.assertTrue((root / "frozen.json").exists())
            rate = float(params.get("--matrix-lr", 0.0005 if arm == "adamw" else 0.01))
            write_run(Path(params["--output"]), phase, arm, rate, seed, .004, p, digest)

        with patch.object(run, "subprocess") as child:
            child.run.side_effect = fake_train
            self.assertEqual(run.run_stage(stage, dest, root), {"decision": "scale_up"})
        self.assertEqual(len(order), 21)
        self.assertEqual(order[:2], [("smoke", "adamw", 42), ("smoke", "muon", 42)])
        self.assertEqual(order[12], ("reference", "adamw", 29))
        self.assertEqual(order[13::2], [("confirm", "adamw", 789), ("confirm", "muon", 1011),
                                         ("confirm", "adamw", 1213), ("confirm", "muon", 1415)])
        (root / "manifest.json").write_bytes(raw)
        files = {}
        for file in root.rglob("*"):
            if file.is_file():
                data = file.read_bytes()
                files[str(file.relative_to(root))] = dict(data=base64.b64encode(data).decode(),
                                                         sha256=hashlib.sha256(data).hexdigest())
        self.assertEqual(len(files), 48)
        self.assertEqual(sum(len(path.read_bytes().splitlines()) for path in root.rglob("eval.jsonl")), 943)
        self.assertEqual(sum(json.loads(path.read_text())["updates"] for path in root.rglob("run.json")), 18_440)
        self.assertLess(sum((root / name).stat().st_size for name in files), 4_000_000)
        self.assertLess(len(json.dumps(files)), 8_000_000)
        if stage == "dense115m":
            smoke_files = {k: v for k, v in files.items()
                           if k.startswith("smoke/") or k in ("manifest.json", "pair.json")}
            with patch.object(pod, "OUT", dest / "standalone"):
                pod.OUT.mkdir()
                pod.receive({"files": smoke_files}, "smoke-115m", "fixture")
            with patch.object(pod, "OUT", dest / "wrong-stage"):
                pod.OUT.mkdir()
                with self.assertRaisesRegex(ValueError, "dense protocol"):
                    pod.receive({"files": files}, "extended", "fixture")
        with patch.object(pod, "OUT", dest):
            pod.receive({"files": files}, stage, "fixture")
        self.assertEqual(len(json.loads((dest / "checksums.json").read_text())), 48)
        result = json.loads((root / "report.json").read_text())
        self.assertEqual(len((root / "paired.csv").read_text().splitlines()), 9)
        self.assertEqual(result["primary_loss"], 6.0)
        self.assertEqual(result["target_comparisons"]["prior_study"]["loss"], p["prior_target"])
        if stage == "dense115m":
            # Even two mutually consistent traces cannot claim another depth.
            for arm in report.ARMS:
                path = root / f"confirm/{arm}-789/run.json"
                meta = json.loads(path.read_text())
                meta["parameters"] = list(expected_parameters(P).values())
                path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "dense protocol"):
                report.summarize(root, p)
            for arm in report.ARMS:
                write_run(root / f"confirm/{arm}-789", "confirm", arm, min(p[arm + "_rates"]), 789, .004, p, digest)
            for seed in p["confirmation_seeds"]:
                write_run(root / f"confirm/muon-{seed}", "confirm", "muon", min(p["muon_rates"]), seed, .0026, p, digest)
            self.assertEqual(report.summarize(root, p)[0]["decision"], "stop_at_115m")
            for seed in p["confirmation_seeds"]:
                write_run(root / f"confirm/muon-{seed}", "confirm", "muon", min(p["muon_rates"]), seed, .004, p, digest)
        self.assertEqual(result["boundary_winners"], ["adamw", "muon"])
        self.assertAlmostEqual(result["target_comparisons"]["prior_study"]["wall_saving_pct"], 28)
        self.assertEqual(result["target_comparisons"]["1400"]["reached"], {"adamw": 4, "muon": 4})
        with self.assertRaises(ValueError):
            report.summarize(root, P)
        # Even if both arms agree, selecting on the tuning split during confirmation must fail.
        for arm in report.ARMS:
            path = root / f"confirm/{arm}-789/run.json"
            meta = json.loads(path.read_text())
            path.write_text(json.dumps(dict(meta, split="tune")))
        with self.assertRaisesRegex(ValueError, "protocol or split"):
            report.summarize(root, p)
        for arm in report.ARMS:
            slope = .001 if arm == "muon" else .004
            write_run(root / f"confirm/{arm}-789", "confirm", arm, min(p[arm + "_rates"]), 789, slope, p, digest)
        result, _ = report.summarize(root, p)
        self.assertEqual(result["decision"], "incomplete")
        self.assertIsNone(result["median_saving_pct"])
        self.assertIsNone(result["target_comparisons"]["prior_study"]["training_saving_pct"])
        self.assertEqual(result["target_comparisons"]["1000"]["reached"]["muon"], 3)
