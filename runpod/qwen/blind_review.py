"""Build an offline text-only packet and join two completed response files."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import random

import changed_rows
import error_stability as es
import label_audit as audit

FIELDS = ["reader", "key", "choice"]
UNCLEAR = "unclear"


def key(i):
    # Opaque IDs for routine masking, not secrecy against a deliberate lookup.
    return "r" + sha256(f"ag-news-290-v1:{i}".encode()).hexdigest()[:16]


def packet(folder, out):
    ep = next(e for e in es.endpoints(es.load()) if e.name == "fixed_200_test")
    test = audit.read_news(folder, "test")
    ids = sorted(set(audit.read_review(ep)) | set(changed_rows.read(ep)))
    random.Random(2902026).shuffle(ids)
    if len(ids) != 290 or any(test[i][0] != y for i, y in zip(ep.row_ids, ep.truth)):
        raise ValueError("Bad review join")
    stories = [[key(i), *(audit.decode(v).replace("\\", " ").strip() for v in test[i][1:])] for i in ids]
    text = json.dumps(stories, ensure_ascii=True).replace("<", r"\u003c")
    template = (es.HISTORY.parent / "blind.html.in").read_text(encoding="utf-8")
    out.write_text(template.replace("__STORIES__", text), encoding="utf-8")


def responses(path, ids, role):
    mapping = {key(i): i for i in ids}
    choices = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError("Invalid review header")
        for row in reader:
            i = mapping.get(row["key"])
            if (None in row or i is None or i in choices or row["reader"] != role
                    or row["choice"] not in (*es.CLASSES, UNCLEAR)):
                raise ValueError(f"Invalid or duplicate review row for {role}")
            choices[i] = row["choice"]
    if set(choices) != ids:
        raise ValueError(f"Incomplete review for {role}")
    return choices


def join(paths, groups):
    """Only an identical, explicit choice can replace a label in the new scenarios."""
    ids = set.union(*groups.values())
    a, b = [responses(path, ids, role) for path, role in zip(paths, ("A", "B"), strict=True)]
    resolved = {i: es.CLASSES.index(a[i]) for i in ids if a[i] == b[i] != UNCLEAR}
    plans, report = [], {}
    for name, selected in groups.items():
        agreed = selected & resolved.keys()
        plans.append(("agreement_" + name, agreed, resolved))
        unclear = sum(UNCLEAR in (a[i], b[i]) for i in selected)
        report[name] = dict(n=len(selected), resolved=len(agreed), unclear=unclear,
                            disagree=len(selected)-len(agreed)-unclear)
    return plans, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ag-news", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Private local HTML, contains news text")
    args = parser.parse_args()
    packet(args.ag_news, args.out)
