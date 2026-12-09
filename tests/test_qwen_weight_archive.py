"""Exercise the worker and client together without allocating a GPU."""
from base64 import b64encode
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "runpod/qwen"), *sys.path]):
    import provider
    import weight_archive as archive
    import worker


class SnapshotTransferTests(unittest.TestCase):
    def test_polled_weights_survive_a_lost_response(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "worker"
            output = Path(folder) / "download"
            arm = root / "performance" / "adamw-55"
            arm.mkdir(parents=True)
            samples = {"168": b"timed" * 1_200_000, "200": b"final" * 1_200_000}
            hashes = {}
            for step, data in samples.items():
                (arm / f"step-{step}.safetensors").write_bytes(data)
                hashes[step] = sha256(data).hexdigest()
            (arm / "result.json").write_text(json.dumps({"snapshot_sha256": hashes}))

            env = {"QWEN_SCOPE": archive.DUAL, "RESULT_TOKEN": "fixture",
                   "MUON_SOURCE_COMMIT": "1" * 40, "RUNPOD_POD_ID": "test-pod"}
            with (patch.dict(os.environ, env), patch.object(worker, "root", root),
                  patch.object(worker, "weight_frames", archive.SnapshotFrames()),
                  patch.object(worker, "state", ("performance", "running")),
                  ThreadingHTTPServer(("127.0.0.1", 0), worker.Handler) as server):
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    url = f"http://127.0.0.1:{server.server_port}/result"

                    def poll():
                        return provider.request(url, token="fixture", limit=20_000_000)

                    stored = {}
                    first = poll()["weight_frame"]["name"]
                    second = poll()
                    expected = archive.declared_weights(second["files"])
                    archive.accept_frame(second["weight_frame"], expected, stored, output)
                    self.assertNotIn(first, stored)
                    self.assertNotIn("weight_frame", poll())
                    worker.state = ("performance", "passed")
                    for _ in expected:
                        archive.accept_frame(poll()["weight_frame"], expected, stored, output)
                    self.assertEqual(stored, expected)
                    for step, data in samples.items():
                        self.assertEqual((output / "adamw-55" / f"step-{step}.safetensors").read_bytes(), data)
                finally:
                    server.shutdown()
                    thread.join()

    def test_rejects_corrupt_or_unlisted_weights_without_overwriting_verified_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            name = "muon-58/step-200.safetensors"
            data = b"original"
            expected = {name: sha256(data).hexdigest()}
            stored = {}
            archive.accept_frame({"name": name, "data": b64encode(data)}, expected, stored, root)
            for frame in ({"name": name, "data": b64encode(b"wrong")},
                          {"name": name, "data": "malformed!"},
                          {"name": name, "error": "missing"}, {"name": "../other", "data": "eA=="}):
                with self.subTest(frame=frame), self.assertRaises(ValueError):
                    archive.accept_frame(frame, expected, stored, root)
            self.assertEqual((root / name).read_bytes(), data)
            self.assertEqual(stored, expected)

    def test_truncated_result_is_a_retryable_poll(self):
        class PartialResponse(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "400")
                self.end_headers()
                self.wfile.write(b'{"status":"passed"')

        with ThreadingHTTPServer(("127.0.0.1", 0), PartialResponse) as server:
            thread = Thread(target=server.handle_request)
            thread.start()
            try:
                with self.assertRaisesRegex(RuntimeError, "Incomplete|unavailable"):
                    provider.request(f"http://127.0.0.1:{server.server_port}/result", token="fixture")
            finally:
                thread.join(5)

    def test_only_declared_endpoint_steps_and_digests(self):
        for step, digest in (("201", "a" * 64), ("../2", "a" * 64), ("2", "x" * 64)):
            files = {"performance/muon-55/result.json": {
                "text": json.dumps({"snapshot_sha256": {step: digest}})}}
            with self.subTest(step=step, digest=digest), self.assertRaisesRegex(ValueError, "manifest"):
                archive.declared_weights(files)
