"""Exercise the full reporting entry point without treating fabricated times as evidence."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report


def write_run(path, phase, arm, rate, seed, slope=0.01):
    p = report.P
    steps = p["screen_updates"] if phase == "screen" else p["max_updates"]
    cadence = p["eval_every"]
    rows = []
    for step in range(0, steps + 1, cadence):
        sec = step * (1.25 if arm == "adamw" else 0.9)
        rows.append(dict(step=step, train_s=sec, wall_s=sec * 1.05,
                         val_loss=10 - step * slope, val_tokens=1000, train_tokens=step * 2000))
    raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
    path.mkdir(parents=True, exist_ok=True)
    (path / "eval.jsonl").write_bytes(raw)
    meta = dict(phase=phase, arm=arm, seed=seed, updates=steps, eval_every=cadence, matrix_lr=rate,
                data_kind="official", device="cuda", dtype="bf16", sdpa="flash", gpu={"uuid": "fixture"},
                versions={}, git_sha="fixture", code_hashes={}, manifest_sha256="dataset", protocol_sha256="protocol",
                initial_sha256=f"weights-{seed}", order_sha256=f"order-{seed}", model_revision="upstream",
                split="tune" if phase == "screen" else "eval", batch=16, microbatch=4, sequence_length=512,
                parameters=[], val_documents=512, valid_training_tokens=rows[-1]["train_tokens"],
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
