"""Version the training schedule separately from the unchanged data cache."""
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROTOCOL_FILE = HERE / "configs/protocol.json"
P = json.loads(PROTOCOL_FILE.read_text())
EXTENSION = json.loads((HERE / "configs/extended.json").read_text())
STUDIES = {"study": P, "extended": P | EXTENSION}


def fingerprint(config):
    # Existing traces identify the original protocol by the file's raw digest.
    if config == P:
        return hashlib.sha256(PROTOCOL_FILE.read_bytes()).hexdigest()
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()
