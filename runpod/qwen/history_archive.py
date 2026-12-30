"""Export just the paired predictions from the six original AG News archives."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from paired_report import DUAL, EQUAL_TIME, EQUAL_TIME_SHA256, MATCHED_FIXED, MODES, read_batch

HISTORY = Path(__file__).with_name("history") / "predictions.json"
HISTORY_SHA256 = "c20f20b07ebc221840f6ecf585908e2c23eef6b523c97ddf7da2df1fe2403bd5"
# Preserve the run order used for the stratified bootstrap.
RUNS = {
    45059026463: ("2b-all", "f4988a52bfcba16ec1fd19244ddf45e04075f70382c15076e37cd8a27d598ee6"),
    45293779666: ("2b-seeds-45-47", "06a44aa5dc5992495757f954cd695b9b5ea9156aa277e927baef0510939a6b4e"),
    45293914752: ("2b-seeds-48-50", "867f6865f2d0723efa9064bc12d42bc88f1b6dc941552e65fcd6791bf8f474d3"),
    47671679153: (MATCHED_FIXED, "d3f3e98a9478285357074d2a06187bee460b5d1bc514977f12b0b362de54206d"),
    48358510029: (DUAL, "57a162f39668a1815a1f49ed4db9e0235c2c3abf14fe85ce5cc96555e8077155"),
    46126970962: (EQUAL_TIME, EQUAL_TIME_SHA256),
}


def load_history(path=HISTORY):
    text = path.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != HISTORY_SHA256:
        raise ValueError("Historical prediction checksum mismatch")
    return json.loads(text)


def export(folder):
    examples = {}
    runs = []
    for run_id, (scope, digest) in RUNS.items():
        path = folder / f"{run_id}.zip"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Wrong source archive for {run_id}")
        # Check provenance, suite completion, ordered pairs, data/row hashes,
        # and recompute Trainer metrics from all predictions before reducing.
        _, commit, pairs = read_batch(path, {scope})
        with ZipFile(path) as archive:
            files = json.loads(archive.read("worker.json"))["files"]

        def read(name):
            return json.loads(files[f"performance/{name}.json"]["text"])

        if not examples:
            for split in ("validation", "test"):
                rows = read(f"{split}-examples")
                examples[split] = {"row_ids": [idx for idx, _ in rows],
                                   "labels": "".join(str(y) for _, y in rows)}

        batch = []
        for pair in pairs:
            seed = pair["seed"]
            if "below_target" in pair:
                raise ValueError("Incomplete equal-time pair")
            row = {"seed": seed}
            for mode in MODES:
                prefix = f"{mode}-{seed}/"
                arm = {"steps": read(prefix + "result")["global_steps"]}
                for split, predictions in read(prefix + "predictions").items():
                    if split not in examples:
                        raise ValueError("Unexpected evaluation split")
                    arm[split] = "".join(str(p) for _, _, p in predictions)
                if scope == DUAL:
                    arm["timed_step"] = pair[mode]["timed_step"]
                    arm["timed_validation"] = "".join(str(p) for _, _, p in read(prefix + "timed-predictions"))
                row[mode] = arm
            batch.append(row)
        runs.append(dict(run_id=run_id, scope=scope, commit=commit, pairs=batch))
    return json.dumps(dict(examples=examples, runs=runs), indent=2) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing <run_id>.zip for every source")
    text = export(parser.parse_args().folder)
    if hashlib.sha256(text.encode()).hexdigest() != HISTORY_SHA256:
        raise ValueError("Export differs from the pinned history")
    print(text, end="")
