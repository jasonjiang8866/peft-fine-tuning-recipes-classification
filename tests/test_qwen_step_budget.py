"""CPU regressions for the equal-time endpoint and its evidence replay."""
import copy
import sys
from pathlib import Path
from unittest.mock import patch
import unittest
from runpod.qwen.profiles import EQUAL_TIME, profile
from runpod.qwen.step_budget import step_budget_result, verify_fixed_arm, verify_timed_arm


def trace(durations):
    return [{"step": step, "ms": ms} for step, ms in enumerate(durations, 1)]


with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "runpod/qwen"), *sys.path]):
    from controller import verify_snapshot


class SnapshotTests(unittest.TestCase):
    def test_crossing_before_at_or_after_step_cap(self):
        digest = "a"*64
        metrics = {"eval_f1": 1, "eval_accuracy": 1, "eval_loss": .1}
        for durations, step in (([1000, 250], 1), ([500, 500], 2), ([400, 450], None)):
            timed = {"step": step, "elapsed_seconds": sum(durations[:step])/1000}
            files = {"performance/validation-examples.json": [[7, 1]]}
            row = dict(global_steps=2, step_time_ms=trace(durations), validation=metrics,
                       timed_snapshot=timed, snapshot_sha256={"2": digest})
            if step is not None:
                timed["validation"] = metrics
                files["arm/timed-predictions.json"] = [[7, 1, 1]]
                files["arm/predictions.json"] = {"validation": [[7, 1, 1]]}
                row["snapshot_sha256"][str(step)] = digest
            cfg = {"snapshot_seconds": 1, "eval_samples": 1}
            verify_snapshot(row, cfg, "arm", files, files.__getitem__)
            timed["step"] = 1 if step is None else None
            with self.assertRaisesRegex(ValueError, "crossing"):
                verify_snapshot(row, cfg, "arm", files, files.__getitem__)


class EqualTimeTests(unittest.TestCase):
    def test_first_crossing_and_step_ceiling(self):
        for ms, cap, expected in (([450, 550], 3, "reached"), ([450, 600], 3, "reached"),
                                  ([450, 550], 2, "reached"), ([450, 450], 2, "step_limit")):
            result = step_budget_result(trace(ms), len(ms), cap, 1)
            self.assertEqual(result["outcome"], expected)
            self.assertEqual(result["elapsed_seconds"], sum(ms) / 1000)
        for ms in ([400], [1000, 20], [100, float("nan")], [True, 10], [0, 500]):
            with self.assertRaises(ValueError):
                step_budget_result(trace(ms), len(ms), 2, 1)
        for rows in (trace([500, 500])[::-1], trace([500, 500])[:1]):
            with self.assertRaises(ValueError):
                step_budget_result(rows, 2, 2, 1)

    def test_controller_replays_timer_and_lr_schedule(self):
        config = profile("performance", EQUAL_TIME)
        row = dict(mode="muon", global_steps=3, step_time_ms=trace([60000]*3),
                   timing={"mean_ms": 60000}, train_wall_seconds=185,
                   step_budget={"elapsed_seconds": 180, "outcome": "reached", "target_seconds": 180},
                   lr_trace=[{"step": i, "lr": [base * i / 20 for base in (.002, .0002)]}
                             for i in (1, 2, 3)])
        self.assertTrue(verify_timed_arm(row, config))
        for field, value in (("step_budget", {}), ("lr_trace", row["lr_trace"][:-1]),
                             ("train_wall_seconds", 179), ("timing", {"mean_ms": 30000})):
            with self.assertRaises(ValueError):
                verify_timed_arm(dict(row, **{field: value}), config)
        wrong_schedule = copy.deepcopy(row)
        wrong_schedule["lr_trace"][-1]["lr"] = [0., 0.]
        with self.assertRaisesRegex(ValueError, "schedule"):
            verify_timed_arm(wrong_schedule, config)

    def test_matched_fixed_trace_and_schedule(self):
        config = dict(max_steps=3, warmup_ratio=.1, learning_rate=.01)
        row = dict(mode="adamw", global_steps=3, start_step=0, resumed_from=None, config=config,
                   step_time_ms=trace([900, 1000, 1100]), train_wall_seconds=3.1,
                   timing={"mean_ms": 1000},
                   lr_trace=[{"step": i, "lr": [lr]} for i, lr in enumerate([.01, .005, 0], 1)])
        verify_fixed_arm(row, config)
        for edits in (dict(global_steps=2), dict(start_step=1), dict(resumed_from="checkpoint"),
                      dict(step_time_ms=trace([1000]*2)), dict(step_time_ms=trace([1, 2, float("nan")])),
                      dict(step_time_ms=trace([900, 1000, 1100])[::-1]), dict(timing={"mean_ms": 900}),
                      dict(train_wall_seconds=2.5), dict(step_budget={}),
                      dict(config=dict(config, step_budget_seconds=180)), dict(lr_trace=[])):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                verify_fixed_arm(dict(row, **edits), config)
