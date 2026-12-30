"""Run the short snapshot workflow with a fake provider and the real poll format."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from runpod import validate

with patch.object(sys, "path", [str(validate.ROOT / "runpod/qwen"), *sys.path]):
    import controller
    import provider
    import weight_archive
    import worker
    from profiles import TRANSFER, profile, stages_for


class TransferSmokeTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.root = Path(tmp) / "worker"
        self.suite = self.root / "performance"
        self.weights = Path(tmp) / "download"
        self.out = Path(tmp) / "evidence"
        self.sha = "b" * 40
        self.pod = "test-pod"
        self.enterContext(patch.dict(os.environ, GITHUB_RUN_ATTEMPT="1", GITHUB_REF="refs/heads/main",
                                     QWEN_SCOPE=TRANSFER, QWEN_REMAINING_USD="2", GITHUB_SHA=self.sha,
                                     MUON_SOURCE_COMMIT=self.sha, RUNPOD_POD_ID=self.pod))
        self.enterContext(patch.object(worker, "root", self.root))
        self.enterContext(patch.object(worker, "weight_frames", weight_archive.SnapshotFrames()))
        self.enterContext(patch.object(controller, "OUT", self.out))
        self.enterContext(patch.object(controller, "WEIGHTS", self.weights))
        self.cfg = profile("performance", TRANSFER)

    def test_profile_is_isolated_and_bounded(self):
        path = self.root / "config.json"
        validate.write_json(path, self.cfg)
        cfg = validate.read_config(path)
        self.assertEqual(stages_for(TRANSFER), ("performance",))
        self.assertEqual((cfg["seeds"], cfg["max_steps"], cfg["checkpoint_step"], cfg["skip_steps"]),
                         ([42], 12, 0, 0))
        self.assertEqual((cfg["snapshot_seconds"], cfg["eval_splits"]), (2, ["validation"]))
        self.assertTrue(cfg["save_predictions"] and cfg["verify_transfer"])
        self.assertNotIn("verify_transfer", profile("performance", weight_archive.DUAL))
        self.assertEqual(profile("smoke", "2b-smoke")["checkpoint_step"], 6)
        self.assertEqual(controller.allocation_minutes(2., .89, TRANSFER), 25)
        self.assertEqual(controller.allocation_minutes(2., 2., TRANSFER), 25)
        self.assertEqual(controller.allocation_minutes(1.5, 2., TRANSFER), 10)
        self.assertEqual(controller.horizon_minutes(TRANSFER), 30)
        self.assertEqual(controller.horizon_minutes(weight_archive.DUAL), 90)
        self.assertEqual(controller.horizon_minutes("all"), 110)
        with self.assertRaisesRegex(ValueError, "USD 2"):
            controller.allocation_minutes(2.01, .89, TRANSFER)
        for field in ("snapshot_seconds", "save_predictions", "eval_splits"):
            validate.write_json(path, {k: v for k, v in cfg.items() if k != field})
            with self.assertRaises(ValueError):
                validate.read_config(path)

    def test_disputed_account_stops_before_saving_or_creating_a_pod(self):
        api = Mock(key="fixture")
        api.listing.return_value = []
        api.call.return_value = {
            "price": {"secure": 2.0}, "dataCenters": [{"id": "r", "availability": "HIGH"}]
        }
        with (patch.object(provider, "read_account", return_value=(10, 0, 497)) as rest,
              patch.object(provider, "read_legacy", return_value=((10, 0, 499), [])) as old,
              self.assertRaisesRegex(RuntimeError, "disagree")):
            controller.run(api)
        self.assertEqual(rest.call_count, 1)
        self.assertEqual(old.call_count, 1)
        self.assertEqual(rest.call_args.args[1], old.call_args.args[2])
        self.assertEqual(api.call.call_count, 1)
        self.assertTrue(api.call.call_args.args[0].startswith("/catalog/"))
        self.assertFalse(self.out.exists())

    def test_cheaper_confirmed_rate_cannot_escape_budget_projection(self):
        api = Mock(key="fixture")
        api.listing.return_value = []
        api.call.return_value = {
            "price": {"secure": 2.0}, "dataCenters": [{"id": "r", "availability": "HIGH"}]
        }
        with (patch.dict(os.environ, QWEN_SCOPE=weight_archive.DUAL, QWEN_REMAINING_USD="3"),
              patch.object(provider, "read_account", return_value=(10, 2, 495)),
              patch.object(provider, "read_legacy") as old,
              self.assertRaisesRegex(RuntimeError, "headroom")):
            controller.run(api)
        old.assert_not_called()
        self.assertEqual(api.call.call_count, 1)
        self.assertFalse(self.out.exists())

    def prepare(self):
        cfg = dict(self.cfg, data_sha256={"train": "c" * 64, "validation": "d" * 64})
        write = validate.write_json
        write(self.suite / "status.json", {"status": "passed"})
        write(self.suite / "resolved-config.json", cfg)
        rows = [[i, i % 4] for i in range(cfg["eval_samples"])]
        write(self.suite / "validation-examples.json", rows)
        final = [[i, y, y] for i, y in rows]
        early = [[i, y, (y + 1) % 4] for i, y in rows]
        for mode in ("adamw", "muon"):
            arm = self.suite / f"{mode}-42"
            write(arm / "predictions.json", {"validation": final})
            write(arm / "timed-predictions.json", early)
            write(arm / "reload-predictions.json", {"2": early, "12": final})
            digests = {}
            for step in (2, 12):
                data = (mode + str(step)).encode() * 100
                (arm / f"step-{step}.safetensors").write_bytes(data)
                digests[str(step)] = sha256(data).hexdigest()
            bases = [.002, .0002] if mode == "muon" else [.0002]
            trace = []
            for i in range(1, 13):
                factor = i / 2 if i < 2 else (12 - i) / 10
                trace.append({"step": i, "lr": [factor * base for base in bases]})
            write(arm / "result.json", dict(
                status="passed", config=cfg, mode=mode, seed=42, start_step=0, resumed_from=None,
                global_steps=12, train_wall_seconds=13, performance_eligible=False, lr_trace=trace,
                integration=dict(bf16_autocast_observed=True, int8_linear_layers=1),
                step_time_ms=[dict(step=i, ms=1000) for i in range(1, 13)],
                timing=dict(mean_ms=1000, timed_steps=12), snapshot_sha256=digests,
                validation=dict(eval_loss=.1, eval_f1=1., eval_accuracy=1.),
                timed_snapshot=dict(step=2, elapsed_seconds=2.,
                                    validation=dict(eval_loss=2., eval_f1=0., eval_accuracy=0.))))

    def test_both_arms_and_lost_poll_replay_end_to_end(self):
        self.prepare()
        api = Mock()
        api.listing.return_value = []
        api.call.side_effect = [
            {"price": {"secure": .89}, "dataCenters": [{"id": "fixture", "availability": "HIGH"}]},
            {"id": self.pod}, {"gpu": {"id": controller.GPUS[0]}, "dataCenterId": "fixture", "cost": .89},
        ]
        received = []

        def poll(url, *, token, limit):
            self.assertTrue(url.endswith("/result"))
            packet = worker.collect("performance", "passed")
            self.assertLess(len(packet), limit)
            response = json.loads(packet)
            received.append(response["weight_frame"]["name"])
            if len(received) == 1:
                raise RuntimeError("lost response")
            return response

        with (patch.object(controller, "budget", return_value={}), patch.object(controller.time, "sleep"),
              patch.object(controller, "request", side_effect=poll)):
            controller.run(api)
        self.assertEqual(api.call.call_count, 3)
        body = api.call.call_args_list[1].args[2]
        self.assertEqual((body["env"]["QWEN_SCOPE"], body["gpu"]["id"]), (TRANSFER, controller.GPUS[0]))
        self.assertEqual(len(received), 5)
        self.assertEqual(received[0], received[-1])
        receipt = json.loads((self.out / "weight-downloads.json").read_text())
        self.assertEqual(len(receipt["sha256"]), 4)
        self.assertEqual(set(received), set(receipt["sha256"]))
        self.assertNotIn("weight_frame", json.loads((self.out / "worker.json").read_text()))
        for name in receipt["sha256"]:
            self.assertEqual((self.weights / name).read_bytes(), (self.suite / name).read_bytes())
        path = self.weights / received[0]
        path.write_bytes(b"corrupted after transfer")
        with self.assertRaisesRegex(ValueError, "checksum"):
            weight_archive.verify_downloads(self.weights, receipt["sha256"])
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            weight_archive.verify_downloads(self.weights, receipt["sha256"])

    def test_client_rejects_wrong_replay_repeated_digest_or_performance_claim(self):
        self.prepare()
        arm = self.suite / "muon-42"

        def verify():
            controller.verify(json.loads(worker.collect("performance", "passed")), self.sha, self.pod, TRANSFER)

        verify()
        path = arm / "result.json"
        row = json.loads(path.read_text())
        validate.write_json(path, dict(row, performance_eligible=True))
        with self.assertRaisesRegex(ValueError, "training evidence"):
            verify()
        validate.write_json(path, dict(row, snapshot_sha256={"2": "a" * 64, "12": "a" * 64}))
        with self.assertRaisesRegex(ValueError, "distinct"):
            verify()
        validate.write_json(path, row)
        validate.write_json(arm / "reload-predictions.json", {"2": [], "12": []})
        with self.assertRaisesRegex(ValueError, "Reloaded"):
            verify()

    def test_transfer_manifest_never_uses_production_steps_or_seeds(self):
        files = {"performance/muon-42/result.json": {
            "text": json.dumps({"snapshot_sha256": {"200": "a" * 64}})}}
        with self.assertRaisesRegex(ValueError, "manifest"):
            weight_archive.declared_weights(files, TRANSFER)
        self.assertEqual(weight_archive.declared_weights(files), {})
