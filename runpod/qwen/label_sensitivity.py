"""Re-score frozen 200-step pairs under shared, retrospective diagnostic scenarios."""
import argparse
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import error_stability as es
import changed_rows
import blind_review
import label_audit as audit


PERSISTENT_SHA = "e143f3e1feb4f1aab794c16eea19720c3ff1aa10e589d0c13cef50addaa0d11e"


def cohorts(fixed):
    if sha256(audit.REVIEW.read_bytes()).hexdigest() != PERSISTENT_SHA:
        raise ValueError("Persistent-error reading changed")
    review = audit.read_review(fixed)
    question = {i for i, r in review.items() if r["review"] == "label_question"}
    high = {i for i in question if review[i]["confidence"] == "high"}
    groups = {"high12": high, "questions15": question, "persistent32": set(review)}
    if list(map(len, groups.values())) != [12, 15, 32]:
        raise ValueError("Review cohort changed")
    return groups, {i: es.CLASSES.index(r["first_read"]) for i, r in review.items()}


def scenario(ep, ids, labels=None):
    """A deletion or one common label per source ID. The input never changes."""
    if not set(ids) <= set(ep.row_ids):
        raise ValueError("Unknown source row")
    positions = np.array([int(i) in ids for i in ep.row_ids])
    if labels is None:
        keep = ~positions
        if not keep.any():
            raise ValueError("Empty evaluation set")
        return replace(ep, truth=ep.truth[keep], row_ids=ep.row_ids[keep],
                       predictions=ep.predictions[:, :, keep])
    y = ep.truth.copy()
    for j in np.flatnonzero(positions):
        value = labels.get(int(ep.row_ids[j]))
        if type(value) is not int or not 0 <= value < len(es.CLASSES):
            raise ValueError("Missing or invalid shared label")
        y[j] = value
    return replace(ep, truth=y)


def compare(ep, rng, draws):
    tables, scores, metrics, _ = es.inference(ep, rng, draws)
    a, m = ep.predictions.transpose(1, 0, 2) == ep.truth
    fixes, losses = int((m & ~a).sum()), int((a & ~m).sum())
    per_seed = []
    for j, seed in enumerate(ep.seeds):
        entry = dict(seed=seed, run=ep.runs[j], confusion=tables[j].tolist())
        for k, (group, key) in enumerate(es.METRICS):
            field = key if group == "overall" else group + "_" + key
            entry[field] = scores[j, :, k].tolist()
        per_seed.append(entry)
    summary = {}
    for group, key in es.METRICS:
        field = key if group == "overall" else group + "_" + key
        v = metrics[group][key]
        summary[field] = {k: v[k] for k in ("adamw", "muon", "delta_pp", "paired_95_pp", "wins", "ties", "losses")}
    if not np.isclose(summary["accuracy"]["delta_pp"], 100 * (fixes - losses) / a.size):
        raise ArithmeticError("Accuracy and paired counts disagree")
    return dict(n=len(ep.truth), support=np.bincount(ep.truth, minlength=4).tolist(),
                corrections=fixes, regressions=losses, metrics=summary, seeds=per_seed)


def accuracy_shift(original, revised, weights):
    """Change in the accuracy gap. Share every draw across both labelings."""
    if not np.array_equal(original.row_ids, revised.row_ids):
        raise ValueError("Shift requires the same rows")
    rows, seeds = weights

    def difference(ep):
        a, m = ep.predictions.transpose(1, 0, 2) == ep.truth
        return m.astype(int) - a

    swing = difference(revised) - difference(original)
    ix = np.flatnonzero(swing.any(axis=0))
    totals = rows[:, ix] @ swing[:, ix].T
    shifts = (totals * seeds).sum(axis=1) / swing.size
    return dict(shift_pp=100 * float(swing.mean()), paired_95_pp=es.quantiles(shifts))


def replay(draws=es.DRAWS, reviewers=None):
    if draws < 1:
        raise ValueError("Positive draw count required")
    eps = {e.name: e for e in es.endpoints(es.load())}
    ep = eps["fixed_200_test"]
    groups, first = cohorts(ep)
    # Reproduce the official stream, which consumes the validation draws first.
    rng = np.random.default_rng(es.BOOTSTRAP_SEED)
    val = eps["fixed_200_validation"]
    es.resample_weights(rng, draws, val.truth, val.groups)
    results = {"official": compare(ep, rng, draws)}
    plans = [(f"{action}_{key}", ids, labels) for key, ids in groups.items()
             for action, labels in (("drop", None), ("first_read", first))]
    changed_plans, analysis = changed_rows.stress(ep)
    changed_ids = {r["row_id"] for r in analysis["rows"]}
    if groups["persistent32"] & changed_ids:
        raise ValueError("Persistent rows cannot have changed correctness")
    plans.extend(changed_plans)
    agreement = None
    if reviewers is not None:
        additional, agreement = blind_review.join(reviewers, dict(groups, changed258=changed_ids))
        plans.extend(additional)
    # Hold the original class strata fixed when comparing two labelings.
    weights = es.resample_weights(np.random.default_rng([es.BOOTSTRAP_SEED, 290]), draws, ep.truth, ep.groups)
    for name, ids, labels in plans:
        if name in results:
            raise ValueError("Duplicate scenario")
        changed = scenario(ep, ids, labels)
        # Keep each scenario's random stream independent of processing order.
        seed = int.from_bytes(sha256(name.encode()).digest()[:4], "big")
        stream = np.random.default_rng([es.BOOTSTRAP_SEED, seed])
        report = compare(changed, stream, draws)
        report["selected_ids"] = sorted(ids)
        if labels is not None:
            report["accuracy_shift"] = accuracy_shift(ep, changed, weights)
            report["changed_ids"] = sorted(map(int, ep.row_ids[ep.truth != changed.truth]))
        results[name] = report
    return dict(input_sha256=es.DIGEST, review_sha256=sha256(audit.REVIEW.read_bytes()).hexdigest(),
                classes=es.CLASSES, arms=es.ARMS, draws=draws, bootstrap_seed=es.BOOTSTRAP_SEED,
                direction="Muon minus AdamW", cohorts={k: sorted(v) for k, v in groups.items()},
                scenarios=results, changed=analysis, agreement=agreement)


def write(out, report):
    out.mkdir(exist_ok=True, parents=True)
    changed_rows.export(out, report["changed"])
    (out / "sensitivity.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (out / "accuracy_shift.csv").open("w", encoding="utf-8", newline="") as h:
        writer = csv.writer(h, lineterminator="\n")
        writer.writerow(["scenario", "gap_change_pp", "low_pp", "high_pp"])
        for name, r in report["scenarios"].items():
            if "accuracy_shift" in r:
                v = r["accuracy_shift"]
                writer.writerow([name, v["shift_pp"], *v["paired_95_pp"]])
    with (out / "sensitivity.csv").open("w", encoding="utf-8", newline="") as h:
        writer = csv.writer(h, lineterminator="\n")
        writer.writerow(["scenario", "rows", "excluded", "changed", "corrections", "regressions",
                         "metric", "adamw", "muon", "gap_pp", "low_pp", "high_pp", "wins", "ties", "losses"])
        for name, r in report["scenarios"].items():
            for key, v in r["metrics"].items():
                writer.writerow([name, r["n"], report["scenarios"]["official"]["n"] - r["n"],
                                 len(r.get("changed_ids", [])), r["corrections"], r["regressions"], key,
                                 v["adamw"], v["muon"], v["delta_pp"], *v["paired_95_pp"],
                                 v["wins"], v["ties"], v["losses"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=es.DRAWS)
    parser.add_argument("--reviewers", nargs=2, type=Path, metavar=("READER_A", "READER_B"))
    args = parser.parse_args()
    write(args.out, replay(args.draws, args.reviewers))
