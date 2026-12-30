"""Serve this Pod's experiment receipts to its owning Actions run."""
import base64
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

import graph_race
import speedrun
import speedrun_graph

HERE = Path(__file__).resolve().parent
PROGRESS = {speedrun.FULL: speedrun, graph_race.FULL: graph_race}
ROOT = Path("/tmp/minimind-job")
RESULT = {"status": "booting"}


def completed_files(root, offset, stage=speedrun.FULL):
    """Send only newly completed trajectories. The poller's offset acknowledges durable copies."""
    runs = PROGRESS[stage].paths(stage)
    if not 0 <= offset <= len(runs):
        raise ValueError("Invalid trajectory offset")
    count = 0
    while count < len(runs) and (root / "results" / runs[count] / "run.json").is_file():
        count += 1
    files = {}
    if count > offset:
        paths = {"manifest.json": root / "cache/manifest.json"}
        for run in runs[offset:count]:
            for filename in ("run.json", "eval.jsonl"):
                name = f"{run}/{filename}"
                paths[name] = root / "results" / name
        total = 0
        for name, path in paths.items():
            total += path.stat().st_size
            if total > 4_000_000 or path.is_symlink():
                raise ValueError("Unexpected trajectory file")
            data = path.read_bytes()
            files[name] = dict(sha256=hashlib.sha256(data).hexdigest(), data=base64.b64encode(data).decode())
    return dict(completed=count, offset=offset, pending=files)


def graph_failure(out, exc):
    """Only return a bounded hint and the count of completed cells, never worker text."""
    tail = (getattr(exc, "stderr", None) or b"")[-16384:].lower()
    hints = ((b"out of memory", "memory"), (b"acc.capture()", "capture"),
             (b"self.graph.replay()", "replay"), (b"gradient comparison", "parity"),
             (b"validation loss drift", "validation"), (b"sigkill", "killed"))
    hint = next((label for match, label in hints if match in tail), "unknown")
    paths = speedrun_graph.paths(speedrun_graph.GPU)
    completed = next((i for i, name in enumerate(paths) if not (out / name).is_file()), len(paths))
    return dict(completed=completed, hint=hint)


def work():
    global RESULT
    stage = "dependencies"
    try:
        ROOT.mkdir(exist_ok=False)
        RESULT = {"status": "running", "stage": stage}
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(HERE / "requirements.txt")], check=True)
        stage = "prepare"
        RESULT = {"status": "running", "stage": stage}
        cache, out = ROOT / "cache", ROOT / "results"
        subprocess.run([sys.executable, str(HERE / "prepare_data.py"), "--output", str(cache)], check=True)
        stage = os.environ["MINIMIND_STAGE"]
        RESULT = {"status": "running", "stage": stage}
        subprocess.run([sys.executable, str(HERE / "run.py"), "--stage", stage,
                        "--cache", str(cache), "--output", str(out)], check=True,
                       stderr=subprocess.PIPE if stage == speedrun_graph.GPU else None)
        files = {}
        total = 0
        # Graph results already contain the verified input manifest.
        extra = [] if stage in (speedrun_graph.GPU, graph_race.FULL) else [cache / "manifest.json"]
        for path in [*extra, *sorted(out.rglob("*"))]:
            if not path.is_file() or path.is_symlink() or path.suffix not in {".json", ".jsonl", ".csv", ".png"}:
                continue
            total += path.stat().st_size
            if total > 4_000_000:
                raise ValueError("Experiment evidence exceeded transfer limit")
            data = path.read_bytes()
            name = "manifest.json" if path.parent == cache else str(path.relative_to(out))
            files[name] = dict(sha256=hashlib.sha256(data).hexdigest(), data=base64.b64encode(data).decode())
        RESULT = dict(status="passed", stage=stage, files=files)
    except Exception as exc:
        detail = graph_failure(ROOT / "results", exc) if stage == speedrun_graph.GPU else {}
        RESULT = dict(status="failed", stage=stage, error=type(exc).__name__, **detail)
        raise


class Results(BaseHTTPRequestHandler):
    def do_GET(self):
        if not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + os.environ["RESULT_TOKEN"]):
            self.send_error(403)
            return
        progress = re.fullmatch(r"/result/([0-9]{1,2})", self.path)
        if self.path != "/result" and not (progress and os.environ["MINIMIND_STAGE"] in PROGRESS):
            self.send_error(404)
            return
        receipt = dict(RESULT, commit=os.environ["MINIMIND_SHA"], pod=os.environ["RUNPOD_POD_ID"])
        if progress and receipt["status"] in ("running", "failed") and receipt["stage"] in PROGRESS:
            receipt.update(completed_files(ROOT, int(progress[1]), receipt["stage"]))
        elif receipt["status"] == "running" and receipt["stage"] == os.environ["MINIMIND_STAGE"]:
            receipt["completed"] = sum(1 for _ in (ROOT / "results").rglob("run.json"))
        payload = json.dumps(receipt).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", 8888), Results)
    threading.Thread(target=work, daemon=True).start()
    server.serve_forever()
