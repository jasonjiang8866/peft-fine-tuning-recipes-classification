"""Synthetic timings exercise replay only. No provisioner or CUDA runtime is imported."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from argparse import Namespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cross_scale as study
from protocol import HERE, P, STUDIES, expected_parameters, fingerprint


def checksum(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fake_archive(root, stage="confirm"):
    spec = study.plan(stage)
    (root / "plan.json").write_text(study.encode(spec))
    manifest = dict(dataset_revision=P["dataset_revision"], dataset_sha256=P["dataset_sha256"],
                    kind="official", model_revision=P["model_revision"], protocol_sha256=fingerprint(P),
                    sequence_length=512, splits=json.loads((HERE / "configs/splits.json").read_text()))
    (root / "manifest.json").write_text(study.encode(manifest))
    for cell in spec["cells"]:
        folder = root / cell["path"]
        folder.mkdir()
        cfg = STUDIES[study.SCALES[cell["scale"]]]
        aux = dict(lr=.0005, weight_decay=.01, decoupled_weight_decay=True)
        muon = cell["arm"] == "muon"
        matrix = (dict(lr=.01, weight_decay=.01, momentum=.95, ns_steps=5, nesterov=True,
                       adjust_lr_fn=None) if muon else dict(aux, lr=.000125))
        records = []
        for step in range(0, spec["updates"] + 1, 20):
            seconds = step * (.12 if muon else .10)
            records.append(dict(step=step, val_loss=4.2 if step >= (500 if muon else 1000) else 5.0,
                                train_s=seconds, wall_s=seconds + step * .02,
                                train_tokens=step * 2000, val_tokens=117394))
        raw = "".join(json.dumps(r) + "\n" for r in records)
        (folder / "eval.jsonl").write_text(raw)
        identity = f"{cell['scale']}-{cell['seed']}"
        meta = dict(phase="scale-" + stage, scale_slot=cell["slot"], arm=cell["arm"], seed=cell["seed"],
                    updates=spec["updates"], matrix_lr=cell["matrix_lr"], eval_every=20,
                    optimizer_settings=[matrix, aux], data_kind="official", device="cuda",
                    dtype="bf16-autocast-fp32-weights", sdpa="FLASH_ATTENTION", peak_vram_bytes=1000,
                    gpu=dict(name="NVIDIA GeForce RTX 4090", uuid="synthetic", driver="test",
                             capability=[8, 9], memory_bytes=2000),
                    versions=dict(torch="2.9.0+cu128", transformers="5.10.1", numpy="2.2.6", cuda="12.8"),
                    git_sha="a" * 40, code_hashes=study.source_hashes(cell["scale"]),
                    manifest_sha256=spec["manifest_sha256"], protocol_sha256=fingerprint(cfg),
                    initial_sha256=checksum(identity), final_sha256=checksum(cell["path"]),
                    order_sha256=cell["order_sha256"], model_revision=cfg["model_revision"],
                    split="eval", batch=16, microbatch=4, sequence_length=512,
                    parameters=list(expected_parameters(cfg).values()), val_documents=512,
                    input_positions=spec["updates"] * 8192, valid_training_tokens=records[-1]["train_tokens"],
                    eval_sha256=checksum(raw))
        (folder / "run.json").write_text(json.dumps(meta))
    return spec


class ProtocolTests(unittest.TestCase):
    def test_design_and_worker_inputs(self):
        spec = study.plan("confirm")
        self.assertEqual((spec["target_ce"], spec["updates"], spec["eval_every"]), (4.264989807875573, 1600, 20))
        self.assertEqual([c["seed"] for c in spec["cells"][::4]], [1617, 1819, 2021, 2223])
        for i in range(4):
            self.assertEqual({(c["scale"], c["arm"]) for c in spec["cells"][i::4]},
                             set(study.ARMS_BY_ID.values()))
        args = Namespace(phase="scale-confirm", scale_slot=0, seed=1617, protocol="extended",
                         arm="adamw", layout=None, matrix_lr=None, profile_next=False)
        self.assertEqual(study.training_profile(args, STUDIES["extended"]), (.000125, 1600))
        for field, value in (("seed", 789), ("scale_slot", -1), ("arm", "muon"), ("matrix_lr", .01),
                             ("layout", "grouped"), ("profile_next", True), ("protocol", "dense115m")):
            with self.subTest(field=field), patch.object(args, field, value), self.assertRaises(ValueError):
                study.training_profile(args, STUDIES["extended"])

    def test_duplicate_old_seed_and_unbalanced_order(self):
        for idx, value in ((0, 1819), (0, 789), (0, 23), (0, 42), (1, "ABCD"), (1, "ABCA")):
            blocks = json.loads(study.LOCK.read_text())["blocks"]
            blocks[0][idx] = value
            with self.subTest(change=value), self.assertRaises(ValueError):
                study.validate_blocks(blocks)

    def test_pinned_permutations(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is required to regenerate the pinned permutations")
        for stage in study.UPDATES:
            spec = study.plan(stage)
            for cell in spec["cells"][::4]:
                count = 2932 if stage == "cpu" else 1_244_554
                n = spec["batch"] * spec["updates"]
                order = np.random.default_rng(cell["seed"]).permutation(count)[:n].astype("<i8")
                self.assertEqual(hashlib.sha256(order).hexdigest(), cell["order_sha256"])

    def test_wrong_cache_stops_before_execution(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(study.subprocess, "run") as launch:
            root = Path(directory)
            (root / "manifest.json").write_text("{}")
            with self.assertRaises(ValueError):
                study.run("confirm", root, root / "out")
            launch.assert_not_called()
            self.assertFalse((root / "out").exists())


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.spec = fake_archive(self.root)
        self.first = self.root / self.spec["cells"][0]["path"]

    def replay(self):
        return study.summarize(self.root, "confirm")

    def rewrite(self, cell, change):
        folder = self.root / self.spec["cells"][cell]["path"]
        path = folder / "eval.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        change(rows)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        run = folder / "run.json"
        meta = json.loads(run.read_text())
        meta["eval_sha256"] = study.digest(path)
        run.write_text(json.dumps(meta))

    def test_eight_pairs_and_reproduced_summary(self):
        result = self.replay()
        self.assertEqual(len(result["pairs"]), 8)
        self.assertEqual(len(result["files"]), 34)
        self.assertTrue(result["qualifies_for_larger_scale"])
        self.assertAlmostEqual(result["medians"]["115M"]["training_saving_pct"], 40)
        self.assertAlmostEqual(result["medians"]["64M"]["step_cost_change_pct"], 20)
        self.assertEqual(result["pairs"][0]["adamw"]["first_hit"]["previous_s"], 98)
        self.assertNotIn("synthetic", study.encode(result))
        summary = self.root / "summary.json"
        summary.write_text(study.encode(result))
        self.assertEqual(study.verify(self.root, "confirm"), result)
        result["medians"]["115M"]["training_saving_pct"] = 80
        summary.write_text(study.encode(result))
        with self.assertRaisesRegex(ValueError, "reproduce"):
            study.verify(self.root, "confirm")

    def test_missing_group_and_replaced_curve(self):
        path = self.first / "eval.jsonl"
        path.write_bytes((self.root / self.spec["cells"][1]["path"] / "eval.jsonl").read_bytes())
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.replay()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.replay()

    def test_invalid_identity_or_receipt(self):
        path = self.first / "run.json"
        original = path.read_text()
        hw = json.loads(original)["gpu"]
        for key, bad in (("seed", 1819), ("scale_slot", 3), ("order_sha256", "b" * 64),
                         ("initial_sha256", "d" * 64), ("code_hashes", {}), ("sdpa", "MATH"),
                         ("gpu", dict(hw, uuid="another")), ("peak_vram_bytes", 2100),
                         ("protocol_sha256", fingerprint(STUDIES["dense115m"])),
                         ("input_positions", 0), ("manifest_sha256", "c" * 64), ("git_sha", "0" * 40)):
            path.write_text(json.dumps({**json.loads(original), key: bad}))
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.replay()

    def test_censoring_withholds_aggregate(self):
        def miss(rows):
            for r in rows[1:]:
                r["val_loss"] = 4.5
        self.rewrite(1, miss)
        result = self.replay()
        self.assertEqual(result["status"], "incomplete")
        self.assertIsNone(result["medians"])
        self.assertIsNone(result["pairs"][0]["comparison"])
        self.assertEqual(result["pairs"][0]["muon"]["first_hit"]["status"], "right_censored")
        self.assertFalse(result["qualifies_for_larger_scale"])

    def test_previous_validation_boundary_is_strict(self):
        self.rewrite(1, lambda rows: rows[25].update(train_s=98., wall_s=108.))
        # Move the rest of the series as well so the interval stays physically plausible.
        def shift(rows):
            for r in rows[26:]:
                r["train_s"] += 38
                r["wall_s"] += 38
        self.rewrite(1, shift)
        result = self.replay()
        self.assertFalse(result["pairs"][0]["comparison"]["resolved_win"])
        self.assertFalse(result["qualifies_for_larger_scale"])

    def test_negative_savings_retained(self):
        def slow(rows):
            for row in rows:
                row["train_s"] *= 2
                row["wall_s"] *= 2
        for i, c in enumerate(self.spec["cells"]):
            if (c["scale"], c["arm"]) == ("115M", "muon"):
                self.rewrite(i, slow)
        result = self.replay()
        self.assertAlmostEqual(result["medians"]["115M"]["training_saving_pct"], -20)
        self.assertFalse(result["qualifies_for_larger_scale"])

    def test_rehashed_impossible_time_is_rejected(self):
        self.rewrite(1, lambda rows: rows[2].update(wall_s=5.))
        with self.assertRaisesRegex(ValueError, "interval"):
            self.replay()

    def test_pilot_never_scores(self):
        pilot = self.root / "pilot"
        pilot.mkdir()
        fake_archive(pilot, "pilot")
        result = study.summarize(pilot, "pilot")
        self.assertEqual(result["status"], "unscored")
        self.assertGreater(result["projected_16_curve_wall_s_excluding_setup"], 0)
        self.assertIsNone(result["medians"])
        self.assertFalse(result["qualifies_for_larger_scale"])
        with self.assertRaises(ValueError):
            study.summarize(pilot, "confirm")

    def test_identical_model_name_does_not_hide_device_switch(self):
        for device, cc in study.DEVICES.items():
            hw = dict(name=device, capability=cc, driver="test", uuid="synthetic", memory_bytes=2048)
            study.check_inputs("confirm", 0, self.spec["manifest_sha256"],
                               self.spec["cells"][0]["order_sha256"], hw)
        with self.assertRaisesRegex(ValueError, "permutation"):
            study.check_inputs("confirm", 0, self.spec["manifest_sha256"], "0" * 64, hw)
        with self.assertRaisesRegex(ValueError, "physical"):
            study.check_device(dict(hw, name="other"))
        # Swap a whole paired block, preserving pair-local equality.
        for cell in self.spec["cells"][-4:]:
            path = self.root / cell["path"] / "run.json"
            meta = json.loads(path.read_text())
            meta["gpu"]["uuid"] = "different"
            path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "physical GPU"):
            self.replay()

    def test_small_but_resolved_gains_do_not_qualify(self):
        def small(rows):
            for r in rows:
                r["train_s"] *= 1.5
                r["wall_s"] *= 1.5
        for i, cell in enumerate(self.spec["cells"]):
            if (cell["scale"], cell["arm"]) == ("64M", "muon"):
                self.rewrite(i, small)
        result = self.replay()
        self.assertTrue(all(p["comparison"]["resolved_win"] for p in result["pairs"]))
        self.assertAlmostEqual(result["medians"]["64M"]["training_saving_pct"], 10)
        self.assertFalse(result["qualifies_for_larger_scale"])

    def test_relabel_and_missing_summary_fail_closed(self):
        with self.assertRaises(FileNotFoundError):
            study.verify(self.root, "confirm")
        plan = self.root / "plan.json"
        self.spec["target_ce"] = 5.1
        plan.write_text(study.encode(self.spec))
        with self.assertRaisesRegex(ValueError, "plan"):
            self.replay()
