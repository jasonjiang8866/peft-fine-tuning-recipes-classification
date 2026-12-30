import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pod
from runpod.qwen import provider


class LifecycleTests(unittest.TestCase):
    def test_cost_and_time_include_reserves(self):
        self.assertEqual(pod.work_seconds(2., 45, 1.), 2400)
        self.assertEqual(pod.work_seconds(2., 45, 2.), 1500)
        for bad in (.9, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                pod.work_seconds(bad, 45, 1.)
        with self.assertRaises(ValueError):
            pod.work_seconds(2., 45, 2.1)

    def test_preflight_uses_minimum_cuda_and_only_reads(self):
        api = Mock()
        api.listing.return_value = []
        api.call.return_value = {"price": {"secure": 1.}, "dataCenters": [{"availability": "HIGH", "id": "r"}]}
        with patch.object(pod, "budget", return_value={"balance_sufficient": True}):
            offer = pod.preflight(api, 2., 45)
        self.assertEqual(offer["requested_regions"], ["r"])
        self.assertIn("minCudaVersion=12.8", api.call.call_args.args[0])
        self.assertEqual(len(api.call.call_args.args), 1)

    def test_limit_without_current_blocks_minimind_before_allocation(self):
        api = Mock()
        api.listing.return_value = []
        api.call.side_effect = [
            {"price": {"secure": 1.0}, "dataCenters": [{"availability": "HIGH", "id": "r"}]},
            {"balanceAmount": 100.0},
            {"spendRate": {"limit": 0}},
        ]
        with self.assertRaisesRegex(RuntimeError, "account:read"):
            pod.preflight(api, 2.0, 45)
        self.assertEqual([c.args[0] for c in api.call.call_args_list[1:]],
                         ["/billing/balance", "/account/limits"])
        self.assertTrue(all(len(c.args) == 1 and not c.kwargs for c in api.call.call_args_list))

    def test_disputed_or_over_cap_preflight_never_creates_a_pod(self):
        api = Mock(key="fixture")
        api.listing.return_value = []
        api.call.return_value = {
            "price": {"secure": 2.0}, "dataCenters": [{"id": "r", "availability": "HIGH"}]
        }
        with (patch.object(provider, "read_account", return_value=(10, 0, 497)),
              patch.object(provider, "read_legacy", return_value=((10, 0, 499), [])),
              self.assertRaisesRegex(RuntimeError, "disagree")):
            pod.preflight(api, 3.0, 90)
        with (patch.object(provider, "read_account", return_value=(10, 1, 493)),
              patch.object(provider, "read_legacy") as old,
              self.assertRaisesRegex(RuntimeError, "headroom")):
            pod.preflight(api, 3.0, 300)
        old.assert_not_called()
        self.assertEqual(api.call.call_count, 2)
        self.assertTrue(all(c.args[0].startswith("/catalog/") for c in api.call.call_args_list))

    def test_missing_or_nonempty_storage_blocks_before_adopting_pod(self):
        owner = "minimind64m-123-1"
        sha = "a" * 40
        row = dict(id="x", name=owner, image=pod.IMAGE,
                   env=dict(BENCH_OWNER=pod.REPOSITORY, BENCH_RUN=owner, MINIMIND_SHA=sha))
        with (tempfile.TemporaryDirectory() as tmp, patch.object(pod, "OUT", Path(tmp)),
              patch.dict(pod.os.environ, GITHUB_SHA=sha), patch.object(pod.time, "sleep")):
            state = dict(owner=owner, sha=sha, image=pod.IMAGE, start=1., rate=1.)
            path = Path(tmp) / "allocation.json"
            pod.save(path, state)
            for fields in [{}, *[dict(mounts=m) for m in (None, False, 0, "", "[]", ["data"], {"global": []})]]:
                api = Mock()
                api.listing.side_effect = [[{**row, **fields}], [], []]
                with self.subTest(fields=fields), self.assertRaisesRegex(RuntimeError, "mounts"):
                    pod.cleanup(api, owner)
                api.call.assert_not_called()
                self.assertEqual(json.loads(path.read_text()), state)

            api = Mock()
            api.listing.return_value = [dict(row, mounts={}), dict(row, name="foreign", mounts=["vol"])]
            with self.assertRaisesRegex(RuntimeError, "ownership"):
                pod.cleanup(api, owner)
            api.call.assert_not_called()

    def test_owned_teardown_and_ambiguous_create(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pod, "OUT", Path(tmp)), \
                patch.dict(pod.os.environ, {"GITHUB_SHA": "a" * 40}), patch.object(pod.time, "sleep"):
            owner = "minimind64m-123-1"
            api = Mock()
            state = {"owner": owner, "sha": "a" * 40, "image": pod.IMAGE, "rate": 1., "start": pod.time.time()}
            p = dict(name=owner, image=pod.IMAGE, id="x", mounts=[], env={"BENCH_OWNER": pod.REPOSITORY, "BENCH_RUN": owner,
                                                               "MINIMIND_SHA": "a" * 40})
            file = Path(tmp) / "allocation.json"
            file.write_text(json.dumps(state))
            api.listing.side_effect = [[p], [], []]
            pod.cleanup(api, owner)
            api.call.assert_called_once_with("/pods/x", "DELETE")
            self.assertEqual(json.loads((Path(tmp) / "cleanup.json").read_text())["successive_absent_reads"], 2)
            file.write_text(json.dumps(state))
            api.reset_mock(side_effect=True)
            api.listing.return_value = []
            with self.assertRaisesRegex(RuntimeError, "unverified"):
                pod.cleanup(api, owner)
            api.call.assert_not_called()
            api.listing.return_value = [dict(p, image="different-image")]
            with self.assertRaisesRegex(RuntimeError, "ownership"):
                pod.cleanup(api, owner)
            api.call.assert_not_called()
