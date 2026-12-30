"""Replay the 115M speedrun on the worker or the standard-library-only controller."""
import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean, median

from protocol import HERE, STUDIES, check_parameters, fingerprint
from report import ARMS, check_pair, check_protocol, crossing, read_run

PLAN = json.loads((HERE / "configs/speedrun.json").read_text())
CONFIG = STUDIES["dense115m"]
LAYOUTS = ("fixed", "grouped")
CELLS = tuple(f"{layout}-{arm}" for layout in LAYOUTS for arm in ARMS)
PHASES = ("speed-cpu", "speed-smoke", "speed-confirm")
CPU, SMOKE, FULL = "cpu-speedrun-115m", "speedrun-smoke-115m", "speedrun-115m"
CPU_PROFILE, PROFILE = "cpu-profile-115m", "profile-115m"
PROFILES = (CPU_PROFILE, PROFILE)
STAGES = (CPU, SMOKE, FULL, *PROFILES)
# A balanced Latin square. Each cell runs in each position once.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def steps(phase, seed):
    if phase == "speed-confirm" and seed in CONFIG["confirmation_seeds"]:
        return PLAN["stop_after"]
    if phase in ("speed-cpu", "speed-smoke") and seed == 42:
        return 2 if phase == "speed-cpu" else CONFIG["smoke_updates"]
    raise ValueError("Unexpected speedrun phase or seed")


def blocks(stage):
    if (stage not in STAGES or fingerprint(CONFIG) != PLAN["dense115m_sha256"]
            or not 0 < PLAN["stop_after"] <= CONFIG["max_updates"]
            or PLAN["stop_after"] % CONFIG["eval_every"]):
        raise ValueError("Unknown stage or incompatible frozen protocol")
    yield ("speed-cpu" if stage in (CPU, CPU_PROFILE) else "speed-smoke"), 42, CELLS
    if stage == FULL:
        for seed, order in zip(CONFIG["confirmation_seeds"], ORDERS, strict=True):
            yield "speed-confirm", seed, tuple(CELLS[i] for i in order)


def paths(stage):
    return [f"{phase}/{seed}/{cell}" for phase, seed, cells in blocks(stage) for cell in cells]


def check_positions(meta, rows):
    batch, width = meta["batch"], meta["sequence_length"]
    fixed = meta["layout"] == "fixed"
    if rows[0]["input_positions"] != 0 or rows[-1]["input_positions"] != meta["input_positions"]:
        raise ValueError("Invalid input position endpoints")
    for prev, row in zip(rows, rows[1:]):
        count = (row["step"] - prev["step"]) * batch
        valid = row["train_tokens"] - prev["train_tokens"]
        slots = row["input_positions"] - prev["input_positions"]
        if (type(slots) is not int or type(valid) is not int or valid < count or slots < valid + count
                or slots > count * width or (fixed and slots != count * width)
                or slots % (meta["microbatch"] * PLAN["alignment"])):
            raise ValueError("Impossible input positions or target count")


def check_block(root, phase, seed, cells, revision=None, manifest_sha=None, gpu_name=None, *, profiling=False):
    runs = {}
    for cell in cells:
        layout, arm = cell.split("-")
        meta, rows = read_run(root / phase / str(seed) / cell)
        if ("graph_race" in meta or ("timeline_sha256" in meta) != profiling
                or (root / phase / str(seed) / cell / "timeline.json").exists() != profiling):
            raise ValueError("Timeline evidence is exclusive to a profile stage")
        if (meta["phase"], meta["seed"], meta["arm"], meta["layout"], meta["updates"], meta["matrix_lr"]) != (
                phase, seed, arm, layout, steps(phase, seed), PLAN["rates"][arm]):
            raise ValueError("Unexpected speedrun cell or learning rate")
        if ((revision and meta["git_sha"] != revision) or (manifest_sha and meta["manifest_sha256"] != manifest_sha)
                or meta["initial_sha256"] == meta["final_sha256"]
                or meta["code_hashes"]["configs/speedrun.json"] != hashlib.sha256(
                    (HERE / "configs/speedrun.json").read_bytes()).hexdigest()):
            raise ValueError("Speedrun source, plan, weights or manifest mismatch")
        if phase == "speed-smoke":
            ms = meta["smoke_ms"]
            if ms["samples"] != CONFIG["smoke_updates"] - 4 or any(
                    not math.isfinite(ms[k]) or ms[k] <= 0 for k in ("input_forward_backward", "clip_optimizer")):
                raise ValueError("Invalid smoke timing")
        elif "smoke_ms" in meta:
            raise ValueError("Unexpected instrumentation in the scored or CPU path")
        if phase == "speed-cpu":
            check_parameters(meta["parameters"], CONFIG)
            if (meta["device"], meta["dtype"], meta["batch"], meta["microbatch"], meta["sequence_length"],
                    meta["eval_every"]) != ("cpu", "fp32", 4, 2, 32, 1):
                raise ValueError("Unexpected CPU profile")
        else:
            check_protocol(meta, CONFIG, "eval")
            if (not meta["gpu"]["uuid"] or (gpu_name and meta["gpu"]["name"] != gpu_name)
                    or not meta["peak_vram_bytes"] or rows[0]["val_loss"] <= PLAN["target_ce"]):
                raise ValueError("Unexpected GPU or initial loss")
        check_positions(meta, rows)
        runs[cell] = meta, rows
    # Each check includes initialization, the original update order, step-zero loss,
    # all target counts, the GPU UUID, code hashes, build and validation split.
    for layout in LAYOUTS:
        a, m = (runs[f"{layout}-{arm}"] for arm in ARMS)
        check_pair(a, m)
        if any(x["input_positions"] != y["input_positions"] for x, y in zip(a[1], m[1], strict=True)):
            raise ValueError("Layout workload differs across optimizers")
    check_pair(runs["fixed-adamw"], runs["grouped-muon"])
    if phase != "speed-confirm":
        limit = 1e-4 if phase == "speed-cpu" else .05
        for arm in ARMS:
            a, b = (runs[f"{layout}-{arm}"][1][-1]["val_loss"] for layout in LAYOUTS)
            if abs(a - b) > limit:
                raise ValueError("Validation loss diverged between layouts during the paired check")
    return runs


def measure(run, scored):
    meta, rows = run
    end = rows[-1]
    hit = crossing(rows, PLAN["target_ce"]) if scored else None
    if hit and hit["status"] == "reached":
        hit["input_positions"] = rows[hit["update"] // meta["eval_every"]]["input_positions"]
    return dict(first_hit=hit, last_ce=end["val_loss"], train_s=end["train_s"], wall_s=end["wall_s"],
                smoke_ms=meta.get("smoke_ms"),
                valid_targets=end["train_tokens"], input_positions=end["input_positions"],
                valid_targets_per_s=end["train_tokens"] / end["train_s"],
                ms_per_update=1000 * end["train_s"] / meta["updates"], peak_vram_bytes=meta["peak_vram_bytes"])


def comparison(records, base, candidate):
    """Keep signed savings alongside the zero-floor challenge score. No dropped seeds."""
    pairs = []
    for rec in records:
        a, b = (rec["cells"][key]["first_hit"] for key in (base, candidate))
        pair = dict(seed=rec["seed"], saving_pct=None, wall_saving_pct=None, resolved_win=False)
        if all(hit["status"] == "reached" and hit["seconds"] > 0 for hit in (a, b)):
            pair.update(saving_pct=100 * (1 - b["seconds"] / a["seconds"]),
                        wall_saving_pct=100 * (1 - b["wall_s"] / a["wall_s"]),
                        resolved_win=b["seconds"] < a["previous_s"])
        pairs.append(pair)
    values = [p["saving_pct"] for p in pairs]
    result = dict(baseline=base, candidate=candidate, pairs=pairs, score_pct=None,
                  signed_mean_pct=None, signed_median_pct=None, wall_mean_pct=None)
    if None not in values:
        result.update(score_pct=mean(max(0., v) for v in values), signed_mean_pct=mean(values),
                      signed_median_pct=median(values), wall_mean_pct=mean(p["wall_saving_pct"] for p in pairs))
    return result


def summarize(root, stage, revision=None, manifest_sha=None, gpu_name=None):
    records, identity = [], None
    profile = None
    for phase, seed, cells in blocks(stage):
        runs = check_block(root, phase, seed, cells, revision, manifest_sha, gpu_name, profiling=stage in PROFILES)
        if stage in PROFILES:
            from training_timeline import replay
            profile = replay(root / phase / str(seed), runs)
        meta = runs["fixed-adamw"][0]
        current = {k: meta[k] for k in ("gpu", "git_sha", "versions", "code_hashes", "manifest_sha256",
                                        "protocol_sha256", "dtype", "sdpa")}
        if identity is not None and identity != current:
            raise ValueError("Speedrun environment changed between seeds")
        identity = current
        measurements = {cell: measure(runs[cell], phase == "speed-confirm") for cell in cells}
        records.append(dict(seed=seed, cells=measurements))
    result = dict(stage=stage, plan=PLAN, checks=records[0], confirmations=records[1:], status="unscored")
    if profile is not None:
        result["profile"] = profile
    if stage == FULL:
        comparisons = {name: comparison(records[1:], base, candidate) for name, base, candidate in (
            ("overall", "fixed-adamw", "grouped-muon"), ("optimizer", "fixed-adamw", "fixed-muon"),
            ("layout_adamw", "fixed-adamw", "grouped-adamw"), ("layout_muon", "fixed-muon", "grouped-muon"),
            ("optimizer_grouped", "grouped-adamw", "grouped-muon"))}
        score = comparisons["overall"]["score_pct"]
        status = "incomplete" if any(c["score_pct"] is None for c in comparisons.values()) else (
            "goal_reached" if score >= PLAN["goal_pct"] else "below_goal")
        result.update(comparisons=comparisons, status=status)
    return result


def run_stage(stage, cache, out):
    out.mkdir(parents=True, exist_ok=False)
    for phase, seed, cells in blocks(stage):
        for cell in cells:
            layout, arm = cell.split("-")
            subprocess.run([sys.executable, str(HERE / "train.py"), "--protocol", "dense115m",
                            "--phase", phase, "--arm", arm, "--layout", layout, "--seed", str(seed),
                            "--cache", str(cache), "--output", str(out / phase / str(seed) / cell),
                            *(["--profile-next"] if stage in PROFILES else [])], check=True)
        check_block(out, phase, seed, cells, profiling=stage in PROFILES)
    summary = summarize(out, stage)
    (out / "speedrun.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return {"status": summary["status"], "stage": stage}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stage", choices=STAGES, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.stage), indent=2, allow_nan=False))
