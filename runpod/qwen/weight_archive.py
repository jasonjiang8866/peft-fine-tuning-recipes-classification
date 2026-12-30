"""Transfer one trainable-weight file per ordinary authenticated result poll."""
import base64
import hashlib
import json
import re
from threading import Lock

from profiles import DUAL, WEIGHT_SCOPES, profile

# The pinned 2B recipe has 49 trainable tensors (under 6 MiB in FP32).
# Leave room for the evidence JSON in the existing 20 MB response limit.
MAX_WEIGHT_BYTES = 8 * 1024**2


def declared_weights(files, scope=DUAL):
    if scope not in WEIGHT_SCOPES:
        raise ValueError("Unexpected snapshot scope")
    cfg = profile("performance", scope)
    weights = {}
    for seed in cfg["seeds"]:
        for mode in ("adamw", "muon"):
            arm = f"{mode}-{seed}"
            result = files.get(f"performance/{arm}/result.json")
            if result is None:
                continue
            for step, digest in json.loads(result["text"])["snapshot_sha256"].items():
                if (not re.fullmatch(r"[1-9][0-9]{0,2}", step) or int(step) > cfg["max_steps"]
                        or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)):
                    raise ValueError("Invalid endpoint weight manifest")
                weights[f"{arm}/step-{step}.safetensors"] = digest
    return weights


def verify_downloads(directory, expected):
    """Read back the files the runner is about to archive."""
    paths = {p.relative_to(directory).as_posix() for p in directory.rglob("*.safetensors")}
    if not expected or paths != set(expected):
        raise ValueError("Incomplete or unexpected endpoint weight files")
    for name, digest in expected.items():
        with (directory / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Downloaded weight checksum mismatch for {name}")


class SnapshotFrames:
    def __init__(self):
        self.sent = set()
        self.replay_index = 0
        self.lock = Lock()

    def next_frame(self, root, weights, finished):
        with self.lock:
            name = next((n for n in weights if n not in self.sent), None)
            if name is None:
                if not finished or not weights:
                    return None
                # A lost response is recoverable after training without an extra endpoint.
                name = list(weights)[self.replay_index % len(weights)]
                self.replay_index += 1
            self.sent.add(name)
        path = root / name
        if not path.is_file() or not 0 < path.stat().st_size <= MAX_WEIGHT_BYTES:
            return {"name": name, "error": "snapshot missing or outside size bound"}
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != weights[name]:
            return {"name": name, "error": "worker checksum mismatch"}
        return {"name": name, "data": base64.b64encode(data).decode("ascii")}


def accept_frame(frame, expected, stored, directory):
    name = frame["name"]
    if name not in expected:
        raise ValueError("Unexpected endpoint weight file")
    if "error" in frame:
        raise ValueError(f"Worker could not read verified endpoint weight {name}")
    encoded = frame["data"]
    if not 0 < len(encoded) <= 4 * ((MAX_WEIGHT_BYTES + 2) // 3):
        raise ValueError(f"Invalid encoded weight size for {name}")
    data = base64.b64decode(encoded, validate=True)
    if len(data) > MAX_WEIGHT_BYTES:
        raise ValueError(f"Invalid decoded weight size for {name}")
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected[name] or (name in stored and stored[name] != digest):
        raise ValueError(f"Endpoint weight checksum mismatch for {name}")
    if name not in stored:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        temporary.write_bytes(data)
        temporary.replace(path)
        stored[name] = digest
