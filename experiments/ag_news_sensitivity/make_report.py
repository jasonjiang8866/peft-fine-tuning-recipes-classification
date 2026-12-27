"""Rebuild the frozen, public AG News report with only the standard library."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HISTORY = ROOT / "runpod/qwen/history"
OUTPUT = ROOT / "docs/AG-News-Sensitivity.html"


def frozen(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected snapshot in {path.name}")
    return raw.decode("utf-8")


def public_data():
    """Read only the reviewed snapshot. Never discover local answers or source text."""
    hashes = {}
    for line in (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ")
        hashes[name] = digest

    def snapshot(name):
        return json.loads(frozen(HERE / name, hashes[name]))

    data = snapshot("run/sensitivity.json")
    if data["draws"] != 20_000 or data["agreement"] is not None or len(data["scenarios"]) != 15:
        raise ValueError("The public report requires the original 15 scenarios")
    for scenario in data["scenarios"].values():
        del scenario["seeds"]
        for name in ("accuracy", "macro_f1", "weighted_f1"):
            low, high = scenario["metrics"][name]["paired_95_pp"]
            if not -1.2 < low < 0 < high < 1.2:
                raise ValueError("Review the intervals and plot scale before updating this snapshot")
    data["cue"] = snapshot("run/cues.json")

    source = HISTORY / "stability"
    review = frozen(source / "Qwen-200step-review.csv", data["review_sha256"])
    with (source / "Qwen-200step-always-wrong.csv").open(encoding="utf-8", newline="") as f:
        votes = {int(row["row_id"]): row for row in csv.DictReader(f)}
    missed = []
    for row in csv.DictReader(review.splitlines()):
        i = int(row["row_id"])
        label = row["first_read"].replace("/", "_")
        swing = int(votes[i]["muon_" + label]) - int(votes[i]["adamw_" + label])
        missed.append(dict(row_id=i, original=row["true_class"], first_read=row["first_read"],
                           alternate=row["alternate"], topic=row["rationale"], corrections=0,
                           regressions=0, net=0, net_if_first=swing, swing=swing, missed=True))
    ids = {r["row_id"] for r in missed}
    if (len(missed) != 32 or ids != set(votes) or sum(r["swing"] for r in missed) != -3
            or len(ids.union(r["row_id"] for r in data["changed"]["rows"])) != 290):
        raise ValueError("Unexpected review membership or paired contribution")
    data["missed"] = missed
    return data


def render():
    template = (HERE / "report.html.in").read_text(encoding="utf-8")
    script = (HERE / "report.js").read_text(encoding="utf-8").rstrip()
    payload = json.dumps(public_data(), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return template.replace("__SCRIPT__", script).replace("__INPUT__", payload.replace("<", r"\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the published page without writing")
    args = parser.parse_args()
    result = render().encode("utf-8")
    if args.check:
        if OUTPUT.read_bytes() != result:
            parser.error("Published report differs from the snapshot")
    else:
        OUTPUT.write_bytes(result)
