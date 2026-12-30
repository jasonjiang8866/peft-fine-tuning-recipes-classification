"""Offline paired diagnostics for the immutable Qwen3.5-2B projection in PR #31.

Only NumPy and the standard library are used. No training or controller imports.
A pair is defined within a protocol, allocation and seed. A row is identified
by (split, row_id). Never concatenate the timed and fixed-step observations.
"""
import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np


SOURCE = "07655148213f29733729deab66797f9618045343"
HISTORY = Path(__file__).with_name("history") / "predictions.json"
DIGEST = "c20f20b07ebc221840f6ecf585908e2c23eef6b523c97ddf7da2df1fe2403bd5"
MANIFEST = {
    "validation": "8b4d9d06c0397e321df76891642c2f51f05d161a38f555286e442e407470d25d",
    "test": "04dd9622ffff9ebf60543e0b75b820faeb3c2aa02fedb68cbdea6147c5f9537e",
}
DUAL = "2b-dual-180s-200-steps"
TIMED = "2b-equal-time-180s"
RUNS = (
    (45059026463, "2b-all", 42, 44),
    (45293779666, "2b-seeds-45-47", 45, 47),
    (45293914752, "2b-seeds-48-50", 48, 50),
    (47671679153, "2b-matched-200-steps", 51, 54),
    (48358510029, DUAL, 55, 58),
    (46126970962, TIMED, 51, 54),
)
CLASSES = ("World", "Sports", "Business", "Sci/Tech")
ARMS = ("adamw", "muon")
BOOTSTRAP_SEED = 20261215
DRAWS = 20_000


@dataclass(frozen=True)
class Endpoint:
    name: str
    split: str
    row_ids: np.ndarray
    truth: np.ndarray
    predictions: np.ndarray  # [pair, arm, row]
    seeds: tuple
    runs: tuple             # one run ID per pair, in archive order
    steps: tuple            # one (AdamW, Muon) tuple per pair

    @property
    def groups(self):
        return tuple(self.runs.count(run) for run in dict.fromkeys(self.runs))


def load(path=HISTORY):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("PR #31 prediction checksum mismatch")
    return json.loads(raw)


def _digits(value):
    if not isinstance(value, str) or not re.fullmatch("[0-3]{1024}", value):
        raise ValueError("Expected exactly 1,024 labels in [0,3]")
    return np.frombuffer(value.encode("ascii"), dtype=np.uint8).astype(int) - 48


def endpoints(data):
    """Validate the entire projection, then partition in PR #31 bootstrap order."""
    examples = data["examples"]
    if set(examples) != set(MANIFEST):
        raise ValueError("Unexpected splits")
    for split, digest in MANIFEST.items():
        ex = examples[split]
        ids = ex["row_ids"]
        labels = _digits(ex["labels"])
        if len(ids) != 1024 or len(set(ids)) != 1024:
            raise ValueError("Duplicate or missing row ID within split")
        manifest = json.dumps(list(zip(ids, labels.tolist())), indent=2) + "\n"
        if hashlib.sha256(manifest.encode()).hexdigest() != digest:
            raise ValueError("Row identity, order or label mismatch")

    runs = data["runs"]
    if len(runs) != len(RUNS):
        raise ValueError("Missing or duplicate allocation")
    for r, (run_id, scope, first, last) in zip(runs, RUNS):
        if (r["run_id"], r["scope"]) != (run_id, scope):
            raise ValueError("Unexpected allocation or order")
        if [p["seed"] for p in r["pairs"]] != list(range(first, last + 1)):
            raise ValueError("Missing, duplicate or out-of-order seed")
        for pair in r["pairs"]:
            if set(pair) != {"seed", *ARMS}:
                raise ValueError("Missing or unexpected arm")
            for mode in ARMS:
                arm = pair[mode]
                keys = {"steps", "validation", "test"}
                if scope == DUAL:
                    keys.update(("timed_step", "timed_validation"))
                if set(arm) != keys:
                    raise ValueError("Wrong endpoint fields")
                if scope != TIMED and arm["steps"] != 200:
                    raise ValueError("Fixed-step pair did not reach 200 steps")
                if scope in (TIMED, DUAL):
                    step = arm["steps" if scope == TIMED else "timed_step"]
                    if type(step) is not int or not 0 < step < 200:
                        raise ValueError("Invalid 180-second step count")

    def build(protocol, batches, split, snapshot=False):
        key = "timed_validation" if snapshot else split
        step = "timed_step" if snapshot else "steps"
        pairs = [p for r in batches for p in r["pairs"]]
        seeds = tuple(p["seed"] for p in pairs)
        if len(set(seeds)) != len(seeds):
            raise ValueError("Duplicate seed in endpoint")
        return Endpoint(
            protocol + "_" + split, split,
            np.array(examples[split]["row_ids"]), _digits(examples[split]["labels"]),
            np.array([[_digits(p[m][key]) for m in ARMS] for p in pairs]),
            seeds, tuple(r["run_id"] for r in batches for _ in r["pairs"]),
            tuple(tuple(p[m][step] for m in ARMS) for p in pairs),
        )

    fixed = [r for r in runs if r["scope"] != TIMED]
    dual = [r for r in runs if r["scope"] == DUAL]
    timed = [r for r in runs if r["scope"] == TIMED]
    result = [
        build("fixed_200", fixed, "validation"),
        build("fixed_200", fixed, "test"),
        build("snapshot_180s", dual, "validation", snapshot=True),
        build("separate_180s", timed, "validation"),
        build("separate_180s", timed, "test"),
    ]
    if sum(e.predictions.size for e in result) != 94_208:
        raise ValueError("Prediction accounting failed")
    return result


def paired_row_interval(delta, groups):
    """Exact bootstrap percentiles of net corrections for one fixed example.

    Each allocation of size g makes g iid draws from its paired outcomes
    {-1, 0, +1}. Convolve their distributions, shifting the origin back by S.
    """
    start = 0
    pmf = np.ones(1)
    for g in groups:
        block = delta[start:start + g]
        if g <= 0 or len(block) != g:
            raise ValueError("Invalid allocation sizes")
        kernel = np.bincount(block + 1, minlength=3) / g
        for _ in range(g):
            pmf = np.convolve(pmf, kernel)
        start += g
    if start != len(delta):
        raise ValueError("Allocation sizes do not cover the pairs")
    return (np.searchsorted(np.cumsum(pmf), [.025, .975]) - start).tolist()


def change_probability(k, s):
    """Probability two distinct observed seeds disagree on correctness."""
    return 2 * k * (s - k) / (s * (s - 1))


def events(ep):
    a, m = ep.predictions.transpose(1, 0, 2) == ep.truth
    return {
        "both_correct": a & m, "corrected": ~a & m, "regressed": a & ~m,
        "both_wrong": ~a & ~m,
        "different_wrong": ~a & ~m & (ep.predictions[:, 0] != ep.predictions[:, 1]),
    }


def samples(ep, ev):
    s = len(ep.seeds)
    counts = {key: v.sum(0) for key, v in ev.items()}
    delta = ev["corrected"].astype(int) - ev["regressed"]
    groups = ep.groups
    result = []
    seeds = "|".join(map(str, ep.seeds))
    for i, rid in enumerate(ep.row_ids):
        y = int(ep.truth[i])
        p = ep.predictions[:, :, i]
        row = dict(endpoint=ep.name, split=ep.split, row_id=int(rid),
                   label=y, true_class=CLASSES[y], pairs=s, seeds=seeds)
        for j, mode in enumerate(ARMS):
            k = int((p[:, j] != y).sum())
            row[mode + "_errors"] = k
            row[mode + "_error_rate"] = k / s
            row[mode + "_change_probability"] = change_probability(k, s)
            row[mode + "_predictions"] = "|".join(map(str, p[:, j]))
        row.update({key: int(v[i]) for key, v in counts.items()})
        for key in ("corrected", "regressed"):
            row[key + "_seeds"] = "|".join(str(ep.seeds[z]) for z in np.flatnonzero(ev[key][:, i]))
        net = row["corrected"] - row["regressed"]
        if net != row["adamw_errors"] - row["muon_errors"]:
            raise ArithmeticError("Broken paired row accounting")
        row.update(net_correct=net, delta_error_pp=-100 * net / s,
                   both_directions=bool(row["corrected"] and row["regressed"]),
                   all_correct=row["both_correct"] == s, all_wrong=row["both_wrong"] == s,
                   distinct_predictions=int(np.unique(p).size))
        row["net_lo"], row["net_hi"] = paired_row_interval(delta[:, i], groups)
        result.append(row)
    return result


def score_tables(tables):
    """Return [..., pair, arm, metric] from [..., pair, arm, true, predicted]."""
    tp = np.diagonal(tables, axis1=-2, axis2=-1)
    support, predicted = tables.sum(-1), tables.sum(-2)

    def ratio(n, d):
        return np.divide(n, d, out=np.zeros_like(n, dtype=float), where=d > 0)

    f1 = ratio(2 * tp, support + predicted)
    n = support.sum(-1)
    accuracy = ratio(tp.sum(-1), n)
    weighted = ratio((f1 * support).sum(-1), n)
    return np.concatenate([
        accuracy[..., None], weighted[..., None], f1.mean(-1, keepdims=True),
        ratio(tp, support), ratio(tp, predicted), f1,
    ], axis=-1)


METRICS = [("overall", k) for k in ("accuracy", "weighted_f1", "macro_f1")] + [
    (label, k) for k in ("recall", "precision", "f1") for label in CLASSES
]


def design(ep):
    y, p = ep.truth, ep.predictions
    # One 16-cell indicator per row, seed and arm. Summing rows yields tables.
    return np.eye(16)[4 * y + p].transpose(2, 0, 1, 3).reshape(len(y), -1)


def resample_weights(rng, draws, truth, groups):
    """Rows shared by all seeds/arms, paired seeds sampled within allocations."""
    counts = np.empty((draws, len(truth)), dtype=np.uint16)
    for c in range(len(CLASSES)):
        ix = np.flatnonzero(truth == c)
        n = len(ix)
        if n:
            counts[:, ix] = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    weights = np.column_stack([rng.multinomial(g, np.full(g, 1 / g), size=draws)
                               for g in groups])
    return counts, weights


def quantiles(deltas):
    return np.quantile(deltas * 100, [.025, .975], axis=0).T.tolist()


def _range(values):
    return np.stack((values.min(0), values.max(0)), axis=-1).tolist()


def inference(ep, rng, draws):
    """Seed-mean differences, per-metric intervals and deletion diagnostics."""
    s = len(ep.seeds)
    x = design(ep)
    tables = x.sum(0).reshape(s, 2, 4, 4).astype(int)
    scores = score_tables(tables)
    delta = scores[:, 1] - scores[:, 0]
    rows, seeds = resample_weights(rng, draws, ep.truth, ep.groups)
    joint = np.empty((draws, len(METRICS)))
    rows_only = np.empty_like(joint)
    for first in range(0, draws, 512):
        block = slice(first, first + 512)
        tm = (rows[block] @ x).reshape(-1, s, 2, 4, 4)
        bm = score_tables(tm)
        d = bm[:, :, 1] - bm[:, :, 0]
        joint[block] = (d * seeds[block, :, None]).sum(1) / s
        rows_only[block] = d.mean(1)
    bounds = {
        "paired_95_pp": quantiles(joint),
        "rows_only_95_pp": quantiles(rows_only),
        "seeds_only_95_pp": quantiles(seeds @ delta / s),
        "leave_seed_out_pp": _range(100 * (delta.sum(0) - delta) / (s - 1)),
    }
    if len(ep.groups) > 1:
        dropped = [delta[np.array(ep.runs) != run].mean(0) for run in dict.fromkeys(ep.runs)]
        bounds["leave_run_out_pp"] = _range(100 * np.array(dropped))
    summary = {key: {} for key in ("overall", *CLASSES)}
    mean = scores.mean(0)
    for i, (group, key) in enumerate(METRICS):
        gap = delta[:, i]
        summary[group][key] = dict(
            adamw=float(mean[0, i]), muon=float(mean[1, i]), delta_pp=float(100 * gap.mean()),
            wins=int((gap > 0).sum()), ties=int((gap == 0).sum()), losses=int((gap < 0).sum()),
            **{k: v[i] for k, v in bounds.items()},
        )
    # Condition on the distinct observed seeds when comparing stability.
    # Also compare seeds within the same allocation to limit run confounding.
    stability = seed_stability(ep, rows)
    for rec in stability:
        if rec["scope"] == "all":
            summary[rec["group"]]["change_probability"] = {
                k: rec[k] for k in ("adamw", "muon", "delta_pp", "rows_only_95_pp")
            }
    return tables, scores, summary, stability


def seed_stability(ep, rows):
    """Average correctness disagreements over unordered pairs of different seeds.

    Use row multiplicities for conditional uncertainty. Seed combinations share
    runs and predictions and must never be resampled as independent observations.
    """
    s = len(ep.seeds)
    i, j = np.triu_indices(s, 1)
    run = np.asarray(ep.runs)
    same = run[i] == run[j]
    errors = ep.predictions != ep.truth
    disagreement = errors[i] != errors[j]
    masks = {"all": np.ones_like(same), "within": same, "across": ~same}
    masks.update({str(r): same & (run[i] == r) for r in dict.fromkeys(ep.runs)})
    records, contrasts = [], []
    for scope, select in masks.items():
        if not select.any():
            continue
        rates = disagreement[select].mean(0)
        for group, mask in strata(ep):
            a, m = rates[:, mask].mean(1).tolist()
            records.append(dict(endpoint=ep.name, group=group, scope=scope,
                                seed_combinations=int(select.sum()), adamw=a, muon=m,
                                delta_pp=100 * (m - a)))
            contrasts.append((rates[1] - rates[0]) * mask / mask.sum())
    intervals = quantiles(rows @ np.array(contrasts).T)
    for rec, bounds in zip(records, intervals, strict=True):
        rec["rows_only_95_pp"] = bounds
    return records


def strata(ep):
    yield "overall", np.ones(len(ep.truth), dtype=bool)
    for i, name in enumerate(CLASSES):
        yield name, ep.truth == i


def breakdown(ep, rows, ev, confusion, metrics):
    """Keep event counts, distinct rows and score contributions separate."""
    s = len(ep.seeds)
    correct = ev["corrected"].sum(0)
    regress = ev["regressed"].sum(0)
    k = (ep.predictions != ep.truth).sum(0)
    result = {}
    for name, mask in strata(ep):
        n = int(mask.sum())
        c, r = correct[mask], regress[mask]
        net = int(c.sum() - r.sum())
        cells = {key: int(value[:, mask].sum()) for key, value in ev.items()}
        cells.update(
            support=n, paired_events=s * n, net_correct=net,
            rows_corrected=int((c > 0).sum()), rows_regressed=int((r > 0).sum()),
            rows_either=int(((c + r) > 0).sum()),
            rows_both_directions=int(((c > 0) & (r > 0)).sum()),
            rows_net_positive=int((c > r).sum()), rows_net_negative=int((c < r).sum()),
            rows_net_tied=int((c == r).sum()),
            all_correct=int(((k[:, mask] == 0).all(0)).sum()),
            all_wrong=int(((k[:, mask] == s).all(0)).sum()),
            all_wrong_same=sum(rows[i]["all_wrong"] and rows[i]["distinct_predictions"] == 1
                               for i in np.flatnonzero(mask)),
            accuracy_contribution_pp=100 * net / (s * len(rows)),
            weighted_f1_contribution_pp=metrics[name]["weighted_f1" if name == "overall"
                                                      else "f1"]["delta_pp"] * n / len(rows),
        )
        for j, mode in enumerate(ARMS):
            errors = k[j, mask]
            cells[mode + "_errors"] = int(errors.sum())
            cells[mode + "_error_rate"] = float(errors.mean() / s)
            cells[mode + "_histogram"] = np.bincount(errors, minlength=s + 1).tolist()
            if name != "overall":
                index = CLASSES.index(name)
                cells[mode + "_fp"] = int(confusion[j, :, index].sum() - confusion[j, index, index])
        if not (cells["adamw_errors"] - cells["muon_errors"] == net
                and sum(cells[t] for t in ("corrected", "regressed", "both_correct", "both_wrong")) == s * n
                and cells["rows_corrected"] + cells["rows_regressed"] - cells["rows_both_directions"]
                == cells["rows_either"]):
            raise ArithmeticError("Inconsistent confusion and event counts")
        result[name] = cells
    return result


def per_seed(ep, ev, scores):
    for i, seed in enumerate(ep.seeds):
        for name, mask in strata(ep):
            row = dict(endpoint=ep.name, group=name, seed=seed, run_id=ep.runs[i],
                       adamw_steps=ep.steps[i][0], muon_steps=ep.steps[i][1],
                       support=int(mask.sum()))
            row.update({k: int(v[i, mask].sum()) for k, v in ev.items()})
            row["net_correct"] = row["corrected"] - row["regressed"]
            for j, (group, key) in enumerate(METRICS):
                if group == name:
                    a, m = scores[i, :, j].tolist()
                    row.update({"adamw_" + key: a, "muon_" + key: m,
                                "delta_" + key + "_pp": 100 * (m - a)})
            yield row


def transitions(ep):
    # Include zero cells, including changes between two different wrong labels.
    codes = 16 * ep.truth + 4 * ep.predictions[:, 0] + ep.predictions[:, 1]
    for i in range(64):
        y, a, m = i // 16, (i // 4) % 4, i % 4
        matches = codes == i
        yield dict(endpoint=ep.name, true_class=CLASSES[y], adamw=CLASSES[a], muon=CLASSES[m],
                   events=int(matches.sum()), distinct_rows=int(matches.any(0).sum()))


def write_csv(path, records):
    keys = dict.fromkeys(k for row in records for k in row)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def analyze(data, draws=DRAWS):
    if type(draws) is not int or draws < 1:
        raise ValueError("Positive draw count required")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    summary = dict(source_commit=SOURCE, sha256=DIGEST, numpy=np.__version__,
                   draws=draws, bootstrap_seed=BOOTSTRAP_SEED, classes=list(CLASSES),
                   direction="Muon minus AdamW", predictions=0, endpoints={})
    outputs = {name: [] for name in ("samples", "persistent_errors", "by_class", "frequency",
                                     "metrics", "by_seed", "transitions", "seed_stability")}
    for ep in endpoints(data):
        ev = events(ep)
        rows = samples(ep, ev)
        tables, scores, metrics, instability = inference(ep, rng, draws)
        confusion = tables.sum(0)
        counts = breakdown(ep, rows, ev, confusion, metrics)
        runs = [dict(run_id=r["run_id"], commit=r["commit"], pairs=ep.runs.count(r["run_id"]))
                for r in data["runs"] if r["run_id"] in ep.runs]
        summary["predictions"] += ep.predictions.size
        summary["endpoints"][ep.name] = dict(
            split=ep.split, manifest_sha256=MANIFEST[ep.split], predictions=ep.predictions.size,
            seeds=list(ep.seeds), allocations=runs, counts=counts, metrics=metrics,
            confusions={mode: confusion[i].tolist() for i, mode in enumerate(ARMS)},
        )
        outputs["samples"].extend(rows)
        outputs["persistent_errors"].extend(r for r in rows if r["all_wrong"])
        outputs["by_seed"].extend(per_seed(ep, ev, scores))
        outputs["transitions"].extend(transitions(ep))
        for rec in instability:
            rec["rows_only_lo_pp"], rec["rows_only_hi_pp"] = rec.pop("rows_only_95_pp")
            outputs["seed_stability"].append(rec)
        for group, record in counts.items():
            keys = dict(endpoint=ep.name, group=group)
            outputs["by_class"].append({**keys, **{k: v for k, v in record.items()
                                                   if not k.endswith("_histogram")}})
            for i in range(len(ep.seeds) + 1):
                outputs["frequency"].append(dict(
                    **keys, errors=i, pairs=len(ep.seeds),
                    adamw_rows=record["adamw_histogram"][i], muon_rows=record["muon_histogram"][i]))
            for metric, values in metrics[group].items():
                row = dict(**keys, metric=metric)
                for k, v in values.items():
                    if isinstance(v, list):
                        row[k + "_lo"], row[k + "_hi"] = v
                    else:
                        row[k] = v
                outputs["metrics"].append(row)
    outputs["Qwen-200step-always-wrong"] = []
    for r in outputs["persistent_errors"]:
        if r["endpoint"] == "fixed_200_test":
            rec = {k: r[k] for k in ("row_id", "true_class", "distinct_predictions")}
            for mode in ARMS:
                predictions = r[mode + "_predictions"].split("|")
                for i, label in enumerate(CLASSES):
                    rec[mode + "_" + label.replace("/", "_")] = predictions.count(str(i))
            for k in ("seeds", "adamw_predictions", "muon_predictions"):
                rec[k] = r[k]
            outputs["Qwen-200step-always-wrong"].append(rec)
    outputs["Qwen-200step-always-wrong"].sort(key=lambda x: (x["true_class"], x["row_id"]))
    return summary, outputs


def write(out, summary, outputs):
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")
    for name, records in outputs.items():
        write_csv(out / (name + ".csv"), records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--input", type=Path, default=HISTORY)
    args = parser.parse_args()
    summary, outputs = analyze(load(args.input), args.draws)
    write(args.out, summary, outputs)
    for name, report in summary["endpoints"].items():
        stats = report["counts"]["overall"]
        print(name, "corrected", stats["corrected"], "regressed", stats["regressed"],
              "all-wrong rows", stats["all_wrong"])


if __name__ == "__main__":
    main()
