"""Machine-independent regression tests. No grading cases or reference implementation."""
from copy import deepcopy
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import controller as c
import worker

SHA = "b"*40
GPU = c.GPU
ENV = dict(GITHUB_SHA=SHA, GITHUB_REPOSITORY=c.REPOSITORY, GITHUB_REF="refs/heads/main",
           GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_RUN_ID="123", GITHUB_RUN_ATTEMPT="1",
           W2_EXPECTED_SHA=SHA, W2_CONFIRM_PAID="false")


def receipt():
    value = dict(before=[1]*4, after=[1]*4, torch="2.9.0+cu128", cuda="12.8", transformers="4.57.1",
                 gpu=GPU, rendered_sha256="a"*64, raw="abc", answer_sha256=hashlib.sha256(b"abc").hexdigest(),
                 peak_allocated_bytes=15000000000, peak_reserved_bytes=16000000000,
                 input_tokens=100, output_ids=[1], load_s=10, generate_s=2)
    return dict(lock_sha256=worker.sha256(c.HERE / "lock.json"), answer=value, prepare_s=1, elapsed_s=14,
                hashes={**c.LOCK["shards"], **{k:"f"*64 for k in c.AUX}})


class Fake:
    def __init__(self):
        self.calls = []
        self.active = []
        self.rate = 1.1
        self.capacity = "LOW"
        self.cost = 1.2
        self.lost = False
        self.amount = 2
        self.charge = 0

    def listing(self, *args):
        return self.active

    def call(self, path, method="GET", body=None):
        self.calls.append((method, path))
        if path.startswith("/catalog/"):
            assert "minCudaVersion=12.8" in path and "5090" in path and "SECURE" in path
            result = {"id":GPU, "price":{"secure":self.rate}, "availability":self.capacity}
            if self.capacity != "NONE":
                result["dataCenters"] = [{"id":"R","availability":self.capacity}]
            return result
        if path.startswith("/billing?"):
            d = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
            end = (d+timedelta(days=1)).isoformat()
            return {"records":[{"startTime":d.isoformat(),"endTime":end,"totalAmount":self.amount}],
                    "metadata":{"recordCount":1,"totals":{"totalAmount":self.amount},
                                "query":{"bucketSize":"day","startTime":d.replace(day=1).isoformat(),"endTime":end}}}
        if path == "/account/limits":
            return {"spendRate":{"current":self.charge}}
        if method == "POST":
            assert path == "/pods" and not self.active and not body["startSsh"]
            assert body["gpu"] == dict(id=GPU, count=1, minCudaVersion="12.8")
            assert set(body["env"]) == {"BENCH_OWNER","BENCH_RUN","MINIMIND_SHA","RESULT_TOKEN"}
            self.active = [dict(body, id="temporary", mounts={}, dataCenterId="R", cost=self.cost)]
            if self.lost:
                raise RuntimeError("Ambiguous result")
            return self.active[0]
        if path == "/pods/temporary":
            if method == "DELETE":
                self.active.clear()
            else:
                return self.active[0]
        else:
            raise AssertionError(path)


class Check(unittest.TestCase):
    def setUp(self):
        self.api = Fake()
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for m in (patch.dict(os.environ, ENV, clear=True), patch.object(c, "Runpod", return_value=self.api),
                  patch.object(c, "OUT", self.root/"public"), patch.object(c, "PRIVATE", self.root/"private"),
                  patch.object(c.pod, "OUT", self.root/"ignore"), patch.object(c.pod, "budget"),
                  patch.object(c.time, "sleep")):
            m.start()
            self.addCleanup(m.stop)

    def paid(self):
        os.environ["W2_CONFIRM_PAID"] = "true"
        with patch.object(c, "request", return_value=dict(receipt(), commit=SHA, pod="temporary",
                                                         stage="generate", status="complete")):
            c.main("run")

    def test_frozen_prompt_and_export(self):
        self.assertEqual(worker.sha256(c.HERE/"prompt.txt"), c.LOCK["prompt_sha256"])
        self.assertEqual(set(worker.AUX), c.AUX)
        self.assertEqual(c.GPU, c.LOCK["gpu"])
        self.assertNotIn("checkout", c.command(SHA))
        self.assertNotIn("test_exam", c.command(SHA))
        self.assertNotIn("judge", c.command(SHA))
        subprocess.run(["bash", "-n", "-c", c.command(SHA)], check=True)

    def test_process_filter(self):
        if sys.platform != "linux":
            self.skipTest("Linux seccomp required by the worker")
        program = "import sys;sys.path.insert(0,'.');import student;print(student.isolate(),student.probe())"
        opts = dict(user=65534, group=65534, extra_groups=[]) if os.geteuid() == 0 else {}
        result = subprocess.check_output([sys.executable, "-ISB", "-c", program], cwd=c.HERE, **opts)
        self.assertEqual(result.strip(), b"[1, 1, 1, 1] [1, 1, 1, 1]")

    def test_no_child_credentials(self):
        with patch.dict(os.environ, RESULT_TOKEN="X", RUNPOD_API_KEY="Y"), patch.object(worker.subprocess, "run") as run:
            run.return_value.stdout = b"{}"
            worker.scenario()
            args = run.call_args.kwargs
            self.assertNotIn("RESULT_TOKEN", args["env"])
            self.assertNotIn("RUNPOD_API_KEY", args["env"])
            self.assertEqual(args["env"]["HF_HUB_OFFLINE"], "1")
            self.assertTrue(args["close_fds"])

    def test_preflight_read_only(self):
        c.main("run")
        self.assertTrue(all(method == "GET" for method, _ in self.api.calls))
        c.pod.budget.assert_called_once_with(self.api, reserve=3)
        self.assertFalse((c.PRIVATE/"allocation.json").exists())

    def test_no_stock_receipt_without_data_centers(self):
        self.api.capacity = "NONE"
        c.main("run")
        pre = json.loads((c.OUT/"preflight.json").read_bytes())
        self.assertEqual((pre["availability"], pre["eligible"], pre["quoted_usd_per_hour"]), ("NONE", 0, 1.1))
        self.assertFalse((c.PRIVATE/"allocation.json").exists())
        with self.assertRaisesRegex(RuntimeError, "No eligible"):
            self.paid()
        self.assertNotIn(("POST","/pods"), self.api.calls)

    def test_invalid_or_contradictory_stock(self):
        ready = {"id":"R","availability":"HIGH"}
        for data in ({}, {"availability":"HIGH"}, {"availability":"UNKNOWN"},
                     {"availability":"NONE","dataCenters":[ready]},
                     {"availability":"LOW","dataCenters":[ready,ready]},
                     {"availability":"LOW","dataCenters":[None]},
                     {"availability":"NONE","dataCenters":None},
                     {"availability":"MEDIUM","dataCenters":[dict(ready, id="")]},
                     {"id":"other","availability":"LOW","dataCenters":[ready]}):
            with self.subTest(data=data), self.assertRaises(RuntimeError):
                c.capacity({"id":GPU, **data})
        self.assertEqual(c.capacity({"id":GPU, "availability":"NONE","dataCenters":[]}), ("NONE",[]))

    def test_ref_attempt_and_hash(self):
        for k,v in dict(GITHUB_REF="refs/heads/example", GITHUB_RUN_ATTEMPT="2", W2_EXPECTED_SHA="c"*40,
                        GITHUB_EVENT_NAME="push").items():
            with patch.dict(os.environ, {k:v}), self.assertRaises(RuntimeError):
                self.paid()
        self.assertFalse(self.api.calls)

    def test_capacity_and_limits(self):
        for k,v in (("capacity","NONE"), ("amount",498), ("charge",496), ("rate",2.01),
                    ("active",[{"env":{"BENCH_OWNER":c.REPOSITORY}}])):
            with patch.object(self.api,k,v), self.assertRaises((ValueError, RuntimeError)):
                self.paid()
        self.assertNotIn(("POST","/pods"), self.api.calls)
        for rate in (None, True, float("nan"), 0, float("inf"), "1.00"):
            with self.assertRaises(ValueError):
                c.check_price(rate)
        self.assertEqual(c.check_price(2),2)
        self.assertEqual(c.WORK,2400)

    def test_one_attempt_and_redacted_output(self):
        self.paid()
        c.main("cleanup")
        self.assertFalse(self.api.active)
        self.assertEqual(self.api.calls.count(("POST","/pods")),1)
        self.assertEqual(self.api.calls.count(("DELETE","/pods/temporary")),1)
        data = json.loads((c.OUT/"first.json").read_bytes())
        self.assertEqual(data["status"], "ungraded")
        self.assertEqual(data["answer"]["raw"], "abc")
        for file in c.OUT.iterdir():
            self.assertNotRegex(file.read_text(), "RESULT_TOKEN|pod_id|temporary|requested_regions|BENCH_RUN")

    def test_creation_timeout_reconciled(self):
        self.api.lost = True
        with self.assertRaises(RuntimeError):
            self.paid()
        self.assertEqual(self.api.calls.count(("POST","/pods")),1)
        self.assertFalse(self.api.active)

    def test_block_allocated_rate(self):
        self.api.cost = 2.1
        with self.assertRaises(ValueError):
            self.paid()
        self.assertFalse(self.api.active)
        self.assertFalse((c.OUT/"first.json").exists())

    def test_receipt_tampering(self):
        value = receipt()
        for k,v in dict(before=[], after=[0]*4, raw="changed", input_tokens=0, output_ids=[],
                        peak_allocated_bytes=0, gpu="other", load_s=-1, cuda="11.8").items():
            bad = deepcopy(value)
            bad["answer"][k] = v
            with self.assertRaises(ValueError):
                c.verify(bad)
        value["hashes"][next(iter(c.LOCK["shards"]))] = "0"*64
        with self.assertRaises(ValueError):
            c.verify(value)


if __name__ == "__main__":
    unittest.main()
