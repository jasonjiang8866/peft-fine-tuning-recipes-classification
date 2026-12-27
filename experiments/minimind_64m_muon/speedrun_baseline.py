"""Recover the historical 115M gap from the published validation curves and paired CSV."""
import csv
import json
import math
import re
from statistics import mean, median

from speedrun import ARMS, CONFIG, HERE, PLAN


def replay():
    page = (HERE.parents[1] / "docs/MiniMind-115M-4090.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r'<script[^>]*type="application/json"[^>]*>(.*?)</script>', page, re.S)[1])["115M"]
    audit = data["audit"]
    target, goal = PLAN["target_ce"], PLAN["goal_pct"]
    rates = {arm: min(audit["screen"][arm], key=lambda row: (row["ce"], row["rate"]))["rate"] for arm in ARMS}
    if (str(data["billing"]["run"]) != PLAN["reference_run"] or audit["sha"] != PLAN["reference_commit"]
            or audit["protocol"] != PLAN["dense115m_sha256"] or data["seeds"] != CONFIG["confirmation_seeds"]
            or audit["targets"][str(CONFIG["primary_update"])]["loss"] != target or rates != PLAN["rates"]):
        raise ValueError("Published reference and speedrun plan disagree")
    with (HERE / "results" / f"115m-{PLAN['reference_run']}.csv").open(newline="") as f:
        source = list(csv.DictReader(f))
    table = {(int(r["seed"]), r["arm"]): r for r in source}
    if len(source) != len(table) or set(table) != {(s, a) for s in data["seeds"] for a in ARMS}:
        raise ValueError("Missing or duplicate historical arm")
    pairs = []
    for seed in data["seeds"]:
        curves = data["tracks"][str(seed)]
        if (curves["adamw"][0] != curves["muon"][0]
                or [e[4] for e in curves["adamw"]] != [e[4] for e in curves["muon"]]):
            raise ValueError("Historical pairs disagree on inputs")
        hits = {}
        for arm in ARMS:
            track, ref = curves[arm], table[seed, arm]
            hit = next(e for e in track if e[3] <= target)
            if (ref["status"] != "reached" or hit[:3] != [int(ref["update"]), float(ref["training_s"]),
                    float(ref["end_to_end_s"])] or hit[4] != int(ref["target_tokens"])
                    or [e[0] for e in track] != list(range(0, track[-1][0] + 1, CONFIG["eval_every"]))):
                raise ValueError("Primary crossing differs from the committed CSV")
            hits[arm] = hit
        a, m = hits["adamw"], hits["muon"]
        saving = 100 * (1 - m[1] / a[1])
        if not all(math.isclose(saving, float(table[seed, arm]["pair_saving_pct"])) for arm in ARMS):
            raise ValueError("Historical saving mismatch")
        deadline = a[1] * (1 - goal / 100)
        last = max((e for e in curves["muon"] if e[1] <= deadline), key=lambda e: e[0])
        pairs.append(dict(seed=seed, adamw_s=a[1], muon_s=m[1], muon_steps=m[0], saving_pct=saving,
                          valid_fraction=m[4] / (m[0] * CONFIG["effective_batch"] * (CONFIG["sequence_length"] - 1)),
                          budget_s=deadline, last_observed_step=last[0], last_observed_ce=last[3]))
    signed = [p["saving_pct"] for p in pairs]
    return dict(reference_run=PLAN["reference_run"], target_ce=target, pairs=pairs,
                score_pct=mean(max(0., v) for v in signed), signed_median_pct=median(signed),
                mean_valid_fraction=mean(p["valid_fraction"] for p in pairs),
                median_last_observed_ce=median(p["last_observed_ce"] for p in pairs),
                required_uniform_speedup=mean(p["muon_s"] / p["budget_s"] for p in pairs),
                required_constant_ms_per_step=1000 / mean(p["muon_steps"] / p["budget_s"] for p in pairs))


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
