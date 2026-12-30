"""Online coordinator. No grader or generated Python execution on the Pod."""
import hashlib
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT / "lock.json").read_bytes())
AUX = ["config.json", "generation_config.json", "merges.txt", "model.safetensors.index.json",
       "tokenizer.json", "tokenizer_config.json", "vocab.json"]
STATE = {"status": "running", "stage": "starting"}


def scenario(smoke=False):
    # Drop credentials, privileges, inherited sockets and any HF user cache.
    with tempfile.TemporaryDirectory() as home:
        env = {"HOME": home, "PATH": "/opt/venv/bin:/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8",
               "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "TRANSFORMERS_OFFLINE": "1",
               "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2",
               "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", "")}
        options = {}
        if os.geteuid() == 0:
            os.chown(home, 65534, 65534)
            options = dict(user=65534, group=65534, extra_groups=[])
        cmd = [sys.executable, "-I", "-B", str(ROOT / "student.py")]
        result = subprocess.run(cmd + (["--smoke"] if smoke else []), cwd=home, env=env,
                                stdin=subprocess.DEVNULL, capture_output=True, check=True, close_fds=True,
                                timeout=120 if smoke else 600, **options)
        return json.loads(result.stdout)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare():
    from huggingface_hub import snapshot_download
    model = ROOT / "model"
    snapshot_download(repo_id=LOCK["model"], revision=LOCK["revision"], token=False, local_dir=model,
                      allow_patterns=AUX + list(LOCK["shards"]), max_workers=2)
    checks = {}
    for name in AUX + list(LOCK["shards"]):
        file = model / name
        if file.is_symlink() or not file.is_file():
            raise ValueError("Unexpected file")
        file.chmod(0o444)
        checks[name] = sha256(file)
        if name in LOCK["shards"] and checks[name] != LOCK["shards"][name]:
            raise ValueError("Model snapshot mismatch")
    return checks


def work():
    global STATE
    start = time.monotonic()
    stage = "smoke"
    try:
        STATE = dict(status="running", stage=stage)
        scenario(smoke=True)
        stage = "prepare"
        STATE = dict(status="running", stage=stage)
        checks = prepare()
        stage = "generate"
        STATE = dict(status="running", stage=stage)
        ready = time.monotonic()
        answer = scenario()
        STATE = dict(status="complete", stage=stage, answer=answer, hashes=checks,
                     lock_sha256=sha256(ROOT / "lock.json"), prepare_s=ready-start,
                     elapsed_s=time.monotonic()-start)
    except Exception:
        # Neither environment, request details nor worker stderr are logged.
        STATE = dict(status="failed", stage=stage)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path != "/result" or not hmac.compare_digest(
                self.headers.get("Authorization", ""), "Bearer " + os.environ["RESULT_TOKEN"]):
            self.send_error(403)
            return
        body = json.dumps(dict(STATE, commit=os.environ["MINIMIND_SHA"],
                               pod=os.environ["RUNPOD_POD_ID"]), allow_nan=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    if sys.argv[1:] == ["--smoke"]:
        print(json.dumps(scenario(smoke=True)))
    else:
        server = ThreadingHTTPServer(("0.0.0.0", 8888), Handler)
        threading.Thread(target=work, daemon=True).start()
        server.serve_forever()
