"""Test both MiniMind sizes through the manual controller without network access."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pod


class DensePodTests(unittest.TestCase):
    def test_stage_identity_and_read_only_default(self):
        env = dict(GITHUB_REPOSITORY=pod.REPOSITORY, GITHUB_SHA="a" * 40, GITHUB_RUN_ID="123",
                   GITHUB_RUN_ATTEMPT="1", GITHUB_REF="refs/heads/main", MINIMIND_USD="5",
                   MINIMIND_MINUTES="240", MINIMIND_CONFIRM_PAID="false", MINIMIND_STAGE="dense115m")
        with (tempfile.TemporaryDirectory() as tmp, patch.object(pod, "OUT", Path(tmp)),
              patch.dict(pod.os.environ, env), patch.object(pod, "Runpod") as provider,
              patch.object(pod, "preflight", return_value={}), patch.object(pod, "launch") as launch,
              patch.object(pod, "cleanup") as cleanup, patch.object(sys, "argv", ["pod.py", "preflight"])):
            pod.main()
            sys.argv[1] = "launch"
            with self.assertRaisesRegex(ValueError, "confirmed"):
                pod.main()
            launch.assert_not_called()
            pod.os.environ["MINIMIND_CONFIRM_PAID"] = "true"
            for stage, size in (("smoke", "64m"), ("extended", "64m"), ("smoke-115m", "115m"),
                                ("dense115m", "115m"), ("profile-115m", "115m"),
                                ("graph-115m", "115m")):
                owner = f"minimind{size}-123-1"
                pod.os.environ["MINIMIND_STAGE"] = stage
                sys.argv[1] = "launch"
                pod.main()
                launch.assert_called_with(provider.return_value, owner, env["GITHUB_SHA"], stage, {})
                sys.argv[1] = "cleanup"
                pod.main()
                cleanup.assert_called_with(provider.return_value, owner)
            sys.argv[1] = "launch"
            for stage in ("cpu-check-115m", "cpu-profile-115m", "cpu-graph-115m"):
                pod.os.environ["MINIMIND_STAGE"] = stage
                with self.assertRaisesRegex(ValueError, "Unknown"):
                    pod.main()
            self.assertEqual(launch.call_count, 6)

    def test_only_report_progress_changes_without_exposing_worker_payloads(self):
        api, sha = Mock(), "b" * 40
        api.call.side_effect = [{"id": "x"}, {"gpu": {"id": pod.GPU}, "dataCenterId": "r", "cost": 1.}]
        offer = dict(total_usd=5, total_minutes=240, requested_regions=["r"])
        heartbeat = dict(status="running", stage="dense115m", commit=sha, pod="x", completed=2, extra="private")
        replies = [heartbeat, heartbeat, dict(heartbeat, completed=3), dict(heartbeat, status="passed")]
        with (tempfile.TemporaryDirectory() as tmp, patch.object(pod, "OUT", Path(tmp)),
              patch.object(pod, "request", side_effect=replies), patch.object(pod.time, "sleep"),
              patch.object(pod, "receive") as receive, patch.object(sys, "stdout", new_callable=io.StringIO) as log):
            pod.launch(api, "minimind115m-123-1", sha, "dense115m", offer)
            state = json.loads((Path(tmp) / "allocation.json").read_text())
            self.assertEqual(state["stage"], "dense115m")
            self.assertEqual(api.call.call_args_list[0].args[2]["env"]["MINIMIND_STAGE"], "dense115m")
            self.assertEqual(api.call.call_count, 2)
            receive.assert_called_once_with(replies[-1], "dense115m", sha)
            self.assertEqual(log.getvalue().splitlines(),
                             [f"MiniMind dense115m | {i} completed trajectories" for i in (2, 3)])
