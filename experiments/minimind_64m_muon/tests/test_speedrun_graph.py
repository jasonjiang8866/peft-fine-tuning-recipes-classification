"""Controller and worker tests without a paid GPU or a network request."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pod
import pod_worker
import speedrun
import speedrun_graph as study
from protocol import CPU_STAGES, GPU_STAGES, HERE, P, fingerprint


def manifest_bytes():
    manifest = dict(kind="official", dataset_sha256=P["dataset_sha256"], dataset_revision=P["dataset_revision"],
                    model_revision=P["model_revision"], protocol_sha256=fingerprint(P),
                    sequence_length=512, splits=json.loads((HERE / "configs/splits.json").read_text()))
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()


def transfer(root):
    files = {}
    for path in root.rglob("*.json"):
        data = path.read_bytes()
        files[path.relative_to(root).as_posix()] = dict(sha256=hashlib.sha256(data).hexdigest(),
                                                       data=base64.b64encode(data).decode())
    pod.receive(dict(files=files), study.GPU, "c" * 40)


def synthesize(root, stage):
    plan = study.PLANS[stage]
    gpu = stage == study.GPU
    counts = [[900] * 4 for _ in range(20)] if gpu else [[56, 44], [59, 38], [49, 53]]
    if gpu:
        counts[0][0] += 213
        root.mkdir(exist_ok=True)
        (root / "manifest.json").write_bytes(manifest_bytes())
    for i, modes in enumerate(study.schedule(stage)):
        for j, mode in enumerate(modes):
            graph = mode == "graph"
            timing = dict(wall_ms=160 if graph else 128, capture_ms=80 if graph else 0,
                          peak_bytes=128, events_ms=[[6, 2]] * 16) if gpu else None
            probes = [dict(batch=b, native_ce=8., candidate_ce=8., native_l2=1., delta_l2=0.,
                           parameters=study.PARAMETERS) for b in (0, 1, 0, 0)]
            data = dict(provenance=study.provenance(stage), block=i, slot=j, mode=mode,
                        device="cuda" if gpu else "cpu", sdpa="FLASH_ATTENTION" if gpu else "MATH",
                        dtype="bf16" if gpu else "fp32", initial_sha256="a" * 64, final_sha256="b" * 64,
                        targets=counts, manifest_sha256=plan["manifest_sha256"], order_sha256=plan["order_sha256"],
                        git_sha="c" * 40, eval_ce=8., parameters=study.PARAMETERS,
                        gpu=dict(name=pod.GPU, uuid="synthetic", memory_bytes=1024) if gpu else None,
                        versions=dict(torch="2.9.0", transformers="5.10.1", numpy="2.2.6", cuda="12.8" if gpu else None),
                        measured_replays=16 if graph else 0, probes=probes, timing=timing)
            dest = root / f"block-{i}/{mode}/run.json"
            dest.parent.mkdir(parents=True)
            dest.write_text(json.dumps(data))


class GraphTests(unittest.TestCase):
    def test_separate_schedule(self):
        self.assertEqual(CPU_STAGES[study.CPU], GPU_STAGES[study.GPU])
        self.assertTrue(set(study.PLANS).isdisjoint(speedrun.STAGES))
        for slot in zip(*study.schedule(study.GPU)):
            self.assertCountEqual(slot, study.MODES)
        self.assertEqual(len(study.paths(study.GPU)), 16)
        self.assertNotIn("graph", study.schedule(study.CPU)[0])
        with self.assertRaises(ValueError):
            study.schedule(speedrun.FULL)

    def test_controller_replays_raw_results_and_never_scores(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pod, "OUT", Path(tmp)):
            root = Path(tmp) / "source"
            synthesize(root, study.GPU)
            report = study.summarize(root, study.GPU)
            self.assertEqual(report["status"], "unscored")
            self.assertNotIn("score_pct", report)
            self.assertEqual(report["comparisons"]["graph_vs_static"]["median_pct"], -25.)
            self.assertEqual(report["comparisons"]["graph_vs_static"]["wins"], 0)
            (root / "graph.json").write_text(json.dumps(report))
            transfer(root)
            self.assertEqual(len(json.loads((pod.OUT / "checksums.json").read_text())), 18)
            with self.assertRaises(ValueError):
                study.verify(root, study.GPU, "d" * 40)
            report["status"] = "goal_reached"
            (root / "graph.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "does not reproduce"):
                study.verify(root, study.GPU)

    def test_standalone_gpu_manifest_and_explicit_partial_inspection(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            root = cache / "results"
            (cache / "manifest.json").write_bytes(manifest_bytes())
            with patch.object(study.subprocess, "run") as worker:
                def fake_worker(*args, **kwargs):
                    if worker.call_count == 1:
                        self.assertEqual((root / "manifest.json").read_bytes(), manifest_bytes())
                        synthesize(root, study.GPU)

                worker.side_effect = fake_worker
                report = study.run_stage(study.GPU, cache, root)
                self.assertEqual(worker.call_count, 16)
            self.assertEqual(study.verify(root, study.GPU), report)
            other = root / "extra.json"
            other.write_text("{}")
            with self.assertRaisesRegex(ValueError, "exactly 16"):
                study.verify(root, study.GPU)
            other.unlink()
            manifest = root / "manifest.json"
            manifest.write_text("{}")
            with self.assertRaisesRegex(ValueError, "manifest"):
                study.verify(root, study.GPU)
            manifest.unlink()
            with self.assertRaisesRegex(ValueError, "manifest"):
                study.summarize(root, study.GPU, manifest=study.PLANS[study.GPU]["manifest_sha256"])
            cmd = [sys.executable, "-S", str(HERE / "speedrun_graph.py"), str(root), "--stage", study.GPU]
            failed = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("manifest.json", failed.stderr)
            partial = json.loads(subprocess.check_output([*cmd, "--cells-only"]))
            self.assertEqual(partial, dict(stage=study.GPU, status="unscored", verification="cells_only",
                                           cuda_graph_verified=False, checked_cells=16,
                                           timings=None, comparisons=None))
            (root / study.paths(study.GPU)[0]).unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                study.summarize(root, study.GPU, cells_only=True)

    def test_impossible_stream_time_fails_offline_and_on_transfer(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pod, "OUT", Path(tmp)):
            root = Path(tmp) / "source"
            synthesize(root, study.GPU)
            report = study.summarize(root, study.GPU)
            name = "block-0/graph/run.json"
            path = root / name
            row = json.loads(path.read_text())
            # Simulate a faulty clock and a summary rebuilt from the same bad window.
            row["timing"]["wall_ms"] = 8
            path.write_text(json.dumps(row))
            report["hashes"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
            report["timings"][0]["graph"]["wall_ms"] = 8 / 16
            report["comparisons"] = study.comparisons(report["timings"])
            (root / "graph.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "exceed"):
                study.verify(root, study.GPU)
            with self.assertRaisesRegex(ValueError, "exceed"):
                transfer(root)
            self.assertFalse((pod.OUT / "checksums.json").exists())

    def test_clock_slack_is_one_sided_and_applies_to_the_full_window(self):
        plan = study.PLANS[study.GPU]
        data = dict(wall_ms=128, capture_ms=0, peak_bytes=1, events_ms=[[6, 2]] * 16)
        row = dict(mode="static", timing=data, gpu=dict(memory_bytes=2))
        for wall, event_total, valid in ((128, 128, True), (160, 128, True), (128, 128.12, True),
                                         (128, 128.14, False), (8, 8.09, True), (8, 8.11, False)):
            with self.subTest(wall=wall, event_total=event_total):
                data.update(wall_ms=wall, events_ms=[[event_total / 32] * 2] * 16)
                if valid:
                    self.assertEqual(study.timing(row, plan, True)["wall_ms"], wall / 16)
                else:
                    with self.assertRaisesRegex(ValueError, "exceed"):
                        study.timing(row, plan, True)

    def test_same_run_cpu_weights_and_exact_replay_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            synthesize(root, study.CPU)
            path = root / "block-0/static/run.json"
            pristine = json.loads(path.read_text())
            for field, bad in (("final_sha256", "d" * 64), ("block", False),
                               ("measured_replays", False), ("slot", 2.0)):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    path.write_text(json.dumps({**pristine, field: bad}))
                    study.summarize(root, study.CPU)
            pristine["probes"][0]["batch"] = False
            path.write_text(json.dumps(pristine))
            with self.assertRaises(ValueError):
                study.summarize(root, study.CPU)

    def test_corrupt_or_partial_cell_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            synthesize(root, study.GPU)
            path = root / "block-0/graph/run.json"
            pristine = path.read_text()
            for key, field, value in (
                    ("probes", 0, {}), ("timing", "events_ms", [[1, 1]] * 15),
                    ("timing", "wall_ms", float("nan")), ("timing", "capture_ms", 0),
                    ("timing", "peak_bytes", 2048), ("gpu", "uuid", "another"),
                    ("targets", 2, [901, 899, 900, 900]), ("provenance", "matrix_lr", .123),
                    (None, "measured_replays", 15), (None, "eval_ce", 8.06), (None, "order_sha256", "a" * 64),
                    (None, "slot", 0), (None, "mode", "static"), (None, "final_sha256", "a" * 64),
                    (None, "sdpa", "MATH"), (None, "device", "cpu")):
                with self.subTest(key=key, field=field):
                    data = json.loads(pristine)
                    (data[key] if key else data)[field] = value
                    path.write_text(json.dumps(data))
                    with self.assertRaises((KeyError, ValueError)):
                        study.summarize(root, study.GPU)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                study.summarize(root, study.GPU)

    def test_worker_failure_is_bounded_and_never_claims_a_result(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pod, "OUT", Path(tmp)):
            for name in study.paths(study.GPU)[:2]:
                path = pod.OUT / name
                path.parent.mkdir(parents=True)
                path.touch()
            exc = RuntimeError("private value")
            exc.stderr = b"untrusted input from a private path: acc.capture()"
            payload = pod_worker.graph_failure(pod.OUT, exc)
            self.assertEqual(payload, dict(completed=2, hint="capture"))
            self.assertEqual(pod.record_graph_failure(payload), "block-0/graph (capture)")
            self.assertEqual(pod.record_graph_failure(dict(completed=16, hint="private value")),
                             "summary or transfer (unknown)")
            self.assertEqual(pod.record_graph_failure(dict(completed=True, hint="capture")), "unknown cell")
            text = (pod.OUT / "graph-failure.json").read_text()
            self.assertNotIn("private", text)
            self.assertEqual(json.loads(text)["status"], "failed_unscored")
            self.assertFalse((pod.OUT / "checksums.json").exists())

    def test_cpu_cannot_report_a_replay_or_a_speedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            synthesize(root, study.CPU)
            report = study.summarize(root, study.CPU)
            self.assertFalse(report["cuda_graph_verified"])
            self.assertIsNone(report["comparisons"])
            self.assertIsNone(report["timings"])
            path = root / "block-0/static/run.json"
            original = path.read_text()
            for key, value in (("delta_l2", .1), ("native_l2", 0), ("candidate_ce", 8.1),
                               ("parameters", 1), ("batch", 1)):
                data = json.loads(original)
                data["probes"][-1][key] = value
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    study.summarize(root, study.CPU)
            path.write_text(json.dumps(dict(json.loads(original), timing={})))
            with self.assertRaisesRegex(ValueError, "CPU"):
                study.summarize(root, study.CPU)


@unittest.skipUnless(os.environ.get("MINIMIND_TEST_CACHE"), "Requires the pinned CPU fixture")
class StaticTests(unittest.TestCase):
    def test_fresh_weights_and_internal_masks_without_reallocating(self):
        import numpy as np
        import torch
        from graph_worker import StaticBatch
        batch = StaticBatch(study.PLANS[study.CPU], "cpu")
        raw = np.zeros((4, 32), dtype=np.uint16)
        raw[:, :3] = [1, 3, 2]
        raw[0, 7] = 5
        for i in range(3):
            source = raw if i != 1 else raw[::-1]
            pointers = tuple(t.data_ptr() for t in (batch.ids, batch.labels, batch.shares))
            batch.stage(source)
            self.assertEqual(pointers, tuple(t.data_ptr() for t in (batch.ids, batch.labels, batch.shares)))
            self.assertEqual(batch.labels.tolist(), np.where(source == 0, -100, source.astype(int)).tolist())
            expected = torch.tensor([5 / 9, 4 / 9])
            torch.testing.assert_close(batch.shares, expected if i != 1 else expected.flip(0))
        with self.assertRaises(ValueError):
            batch.stage(raw[:, :-1])
        with self.assertRaises(ValueError):
            batch.stage(raw * 0)

    def test_captured_address_guard_on_cpu_tensors(self):
        from types import SimpleNamespace
        import torch
        from graph_worker import Accumulator

        net = torch.nn.Linear(3, 2)
        net.model = SimpleNamespace(forward=None, freqs_cos=torch.ones(1), freqs_sin=torch.zeros(1))
        acc = Accumulator(net, "static", study.PLANS[study.CPU], "cpu")
        with self.assertRaisesRegex(ValueError, "preallocated"):
            acc.storage_addresses()
        net(torch.ones(1, 3)).sum().backward()
        acc.graph = object()  # Exercise the guard alone, never simulate a successful replay.
        acc.addresses = acc.storage_addresses()
        acc.check_addresses()
        for obj, key in ((acc.static, "ids"), (acc.static, "labels"), (acc.static, "shares"),
                         (net.model, "freqs_cos"), (net.weight, "grad")):
            old = getattr(obj, key)
            setattr(obj, key, old.clone())
            with self.assertRaisesRegex(ValueError, "storage"):
                acc.check_addresses()
            setattr(obj, key, old)
        with torch.no_grad():
            net.weight.add_(1)
        acc.check_addresses()

    def test_pinned_dense_path_avoids_host_scalar_reads(self):
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode
        import graph_worker as worker
        import train

        class Reads(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.count = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func is torch.ops.aten._local_scalar_dense.default:
                    self.count += 1
                return func(*args, **(kwargs or {}))

        model = train.load_model(Path(os.environ["MINIMIND_TEST_CACHE"]), 42, speedrun.CONFIG)
        worker.check_model(model, 32)
        ids = torch.ones((2, 32), dtype=torch.long)
        with torch.no_grad(), Reads() as native:
            expected = model(ids, labels=ids).loss
        self.assertGreater(native.count, 0)
        acc = worker.Accumulator(model, "static", study.PLANS[study.CPU], "cpu")
        with torch.no_grad(), Reads() as fixed:
            actual = model(ids, labels=ids).loss
        self.assertEqual(fixed.count, 0)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        with self.assertRaises(ValueError):
            model(ids, attention_mask=ids)
        acc.mode = "graph"
        with self.assertRaises(ValueError):
            acc.capture()
        model.model.freqs_cos[0, 0] = 0
        with self.assertRaises(ValueError):
            worker.check_model(model, 32)
