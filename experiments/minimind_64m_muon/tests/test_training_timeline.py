"""Replay synthetic overlapping CUDA intervals and guard the unscored diagnostic."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import speedrun
from protocol import GPU_STAGES
import training_timeline as timeline


def sample(arm, cuda=True):
    events = []

    def event(cat, name, ts, dur):
        events.append(dict(ph="X", cat=cat, name=name, ts=ts, dur=dur,
                           args={"private": "/home/worker"}, pid=123, tid=456))

    def phase(name, ts, dur):
        event("user_annotation", "minimind/" + name, ts, dur)

    phase("step", 100, 100)
    phase("prepare", 101, 2)
    phase("accumulate", 105, 45)
    phase("clip", 150, 5)
    if arm == "muon":
        phase("muon", 155, 20)
    phase("adamw", 175, 10)
    phase("drain", 186, 10)
    if cuda:
        event("cuda_runtime", "cudaLaunchKernel", 105, 2)
        event("cuda_runtime", "cudaStreamSynchronize", 180, 10)
        event("cuda_runtime", "cudaMemcpyAsync", 108, 2)
        event("gpu_memcpy", "Memcpy HtoD (Pageable -> Device)", 110, 10)
        event("gpu_memcpy", "Memcpy DtoD", 122, 4)
        event("kernel", "name hidden", 115, 15)
        event("kernel", "concurrent", 120, 20)
        event("kernel", "final", 155, 30)
        event("gpu_memset", "Memset", 160, 5)
        event("kernel", "unrelated", 90, 4)
        event("cuda_driver", "cuLaunchKernel", 105, 2)
    return timeline.compact(events)


def write_timeline(path, meta):
    arm = meta["arm"]
    data = dict(cell=path.name, step=21, valid_targets=3100,
                input_positions=8192 if meta["layout"] == "fixed" else 4608,
                order_sha256="a" * 64, trace=sample(arm))
    raw = json.dumps(data).encode()
    (path / "timeline.json").write_bytes(raw)
    meta["timeline_sha256"] = hashlib.sha256(raw).hexdigest()
    meta["code_hashes"]["training_timeline.py"] = hashlib.sha256(Path(timeline.__file__).read_bytes()).hexdigest()


class TimelineTests(unittest.TestCase):
    def test_device_coverage_uses_union_and_separates_host_calls(self):
        trace = sample("muon")
        self.assertNotIn("/home/", json.dumps(trace))
        self.assertNotIn("name hidden", json.dumps(trace))
        result = timeline.analyze(trace, "muon", "cuda")
        self.assertEqual(result["step_ns"], 100_000)
        self.assertEqual(result["host_phase_ns"]["muon"], 20_000)
        cuda = result["cuda"]
        self.assertEqual(cuda["counts"]["kernel"], 3)
        self.assertEqual(cuda["counts"]["launch"], 1)
        self.assertEqual(cuda["union_ns"]["kernel"], 55_000)
        self.assertEqual(cuda["union_ns"]["h2d"], 10_000)
        self.assertEqual(cuda["union_ns"]["copy"], 4_000)
        self.assertEqual(cuda["union_ns"]["sync"], 10_000)
        self.assertEqual(cuda["uncovered_during_runtime_ns"]["sync"], 5_000)
        self.assertEqual(cuda["uncovered_during_runtime_ns"]["launch"], 2_000)
        self.assertEqual(cuda["active_ns"], 60_000)
        self.assertEqual(cuda["uncovered_ns"], 40_000)
        self.assertEqual(cuda["interior_gap_ns"], 15_000)
        self.assertEqual(cuda["uncovered_during_host_phase_ns"]["accumulate"], 15_000)
        self.assertEqual(cuda["uncovered_during_host_phase_ns"]["muon"], 0)

    def test_cpu_does_not_imply_cuda_measurements(self):
        trace = sample("adamw", False)
        self.assertIsNone(timeline.analyze(trace, "adamw", "cpu")["cuda"])
        with self.assertRaises(ValueError):
            timeline.analyze(trace, "adamw", "cuda")
        with self.assertRaises(ValueError):
            timeline.analyze(sample("adamw"), "adamw", "cpu")
        with self.assertRaises(ValueError):
            timeline.compact([])
        self.assertNotIn(speedrun.CPU_PROFILE, GPU_STAGES)

    def test_invalid_windows_activity_and_scope_are_rejected(self):
        valid = sample("muon")
        for key in ("kernel", "launch", "h2d"):
            trace = copy.deepcopy(valid)
            trace["events_ns"][key] = []
            with self.assertRaisesRegex(ValueError, "requires real"):
                timeline.analyze(trace, "muon", "cuda")
        for span in ([0, 0], [0, 100_001], [-1, 3], [1, True], [1, float("nan")]):
            trace = copy.deepcopy(valid)
            trace["events_ns"]["kernel"].append(span)
            with self.assertRaisesRegex(ValueError, "interval"):
                timeline.analyze(trace, "muon", "cuda")
        valid["phases_ns"]["adamw"] = [4, 15]
        with self.assertRaisesRegex(ValueError, "reordered"):
            timeline.analyze(valid, "muon", "cuda")
