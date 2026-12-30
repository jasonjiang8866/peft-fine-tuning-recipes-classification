"""Replay Qwen3.5-2B F1 gaps with paired resampling of training seeds and evaluation rows."""
import argparse
import json

import numpy as np

from history_archive import DUAL, EQUAL_TIME, MODES, load_history

CLASSES = ("World", "Sports", "Business", "Sci/Tech")
SEED = 20261215
DRAWS = 20_000


def f1(confusions):
    """Input ends in [true class, predicted class]. Return weighted and per-class F1."""
    support = confusions.sum(axis=-1)
    denominator = support + confusions.sum(axis=-2)
    correct = confusions.diagonal(axis1=-2, axis2=-1)
    per_class = np.divide(2 * correct, denominator, out=np.zeros_like(correct, dtype=float),
                          where=denominator > 0)
    return (per_class * support).sum(axis=-1) / support.sum(axis=-1), per_class


def interval(rng, draws, labels, indicators, groups):
    # Each draw uses the SAME evaluation row multiplicities for both optimizers
    # and every seed. Preserve the observed class counts and run sizes.
    counts = np.empty((draws, len(labels)), dtype=np.uint16)
    for category in range(4):
        rows = np.flatnonzero(labels == category)
        n = len(rows)
        if n:
            counts[:, rows] = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    weights = np.column_stack([rng.multinomial(g, np.full(g, 1 / g), size=draws) for g in groups])
    gaps = np.empty(draws)
    for start in range(0, draws, 512):
        block = slice(start, start + 512)
        tables = (counts[block] @ indicators).reshape(-1, sum(groups), 2, 4, 4)
        scores, _ = f1(tables)
        gaps[block] = ((scores[:, :, 1] - scores[:, :, 0]) * weights[block]).sum(axis=1) / sum(groups)
    return np.quantile(100 * gaps, [.025, .975]).tolist()


def summarize(runs, labels, key, rng, draws):
    groups = [len(run["pairs"]) for run in runs]
    pairs = [pair for run in runs for pair in run["pairs"]]
    seeds = [pair["seed"] for pair in pairs]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate training seed in endpoint")
    # Convert the archived string of class IDs to indicators for 16 confusion
    # matrix cells per arm. Row order follows the pinned manifest for the split.
    truth = np.array(list(labels), dtype=int)
    predictions = np.array([list(pair[m][key]) for pair in pairs for m in MODES], dtype=int)
    indicators = np.eye(16)[truth * 4 + predictions].transpose(1, 0, 2).reshape(len(truth), -1)
    scores, classes = f1(indicators.sum(axis=0).reshape(len(pairs), 2, 4, 4))
    delta = 100 * (scores[:, 1] - scores[:, 0])
    loo = (delta.sum() - delta) / (len(delta) - 1)
    steps = "timed_step" if key == "timed_validation" else "steps"
    per_seed = [dict(seed=p["seed"], steps={m: p[m][steps] for m in MODES},
                     weighted_f1=dict(zip(MODES, scores[i].tolist())), delta_pp=float(delta[i]))
                for i, p in enumerate(pairs)]
    mean_class = classes.mean(axis=0)
    return {
        "runs": [run["run_id"] for run in runs],
        "mean_weighted_f1": dict(zip(MODES, scores.mean(axis=0).tolist())),
        "mean_delta_pp": float(delta.mean()), "median_delta_pp": float(np.median(delta)),
        "muon_wins": int((delta > 0).sum()), "ties": int((delta == 0).sum()),
        "leave_one_seed_out_range_pp": [float(loo.min()), float(loo.max())],
        "paired_bootstrap_95_pp": interval(rng, draws, truth, indicators, groups),
        "by_class": {
            name: dict(support=int((truth == i).sum()), mean_f1=dict(zip(MODES, mean_class[:, i].tolist())),
                       delta_pp=float(100 * (mean_class[1, i] - mean_class[0, i])))
            for i, name in enumerate(CLASSES)
        },
        "pairs": per_seed,
    }


def report(data, draws=DRAWS):
    rng = np.random.default_rng(SEED)
    runs = data["runs"]
    fixed = [r for r in runs if r["scope"] != EQUAL_TIME]
    dual = [r for r in runs if r["scope"] == DUAL]
    timed = [r for r in runs if r["scope"] == EQUAL_TIME]
    val = data["examples"]["validation"]["labels"]
    test = data["examples"]["test"]["labels"]
    return {
        "bootstrap_seed": SEED, "draws": draws, "numpy": np.__version__,
        "fixed_200_validation": summarize(fixed, val, "validation", rng, draws),
        "fixed_200_test": summarize(fixed, test, "test", rng, draws),
        "snapshot_180s_validation": summarize(dual, val, "timed_validation", rng, draws),
        "separate_180s_validation": summarize(timed, val, "validation", rng, draws),
        "separate_180s_test": summarize(timed, test, "test", rng, draws),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(report(load_history()), indent=2, allow_nan=False))
