"""Three-arm MiniMind 115M time-to-CE challenge. Replay needs only Python's standard library."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import speedrun
import speedrun_graph as diagnostic
from protocol import HERE, check_parameters, fingerprint
from report import check_pair, check_protocol, read_run

CPU, FULL = STAGES = ("cpu-speedrun-graph-115m", "speedrun-graph-115m")
A, M, G = "fixed-adamw", "fixed-muon", "graph-muon"
PLAN = json.loads((HERE / "configs/graph_race.json").read_text())
EXTRA_FILES = ("graph_race.py", "graph_worker.py", "speedrun_graph.py", "configs/graph.json", "configs/graph_race.json")
SOURCES = set(diagnostic.FILES) | set(EXTRA_FILES) | {"report.py"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blocks(stage):
    seeds = [42, *speedrun.CONFIG["confirmation_seeds"]]
    if (stage not in STAGES or fingerprint(speedrun.CONFIG) != speedrun.PLAN["dense115m_sha256"]
            or [b["seed"] for b in PLAN["blocks"]] != seeds or speedrun.PLAN["stop_after"] != 1200):
        raise ValueError("Unexpected stage or Speedrun protocol")
    if stage == CPU:
        yield "speed-cpu", 42, (A, M, "static-muon")
        return
    for block in PLAN["blocks"]:
        if sorted(block["order"]) != list("AGM"):
            raise ValueError("Incomplete three-arm block")
        cells = tuple({"A": A, "M": M, "G": G}[key] for key in block["order"])
        yield "speed-smoke" if block["seed"] == 42 else "speed-confirm", block["seed"], cells


def paths(stage):
    return [f"{phase}/{seed}/{c}" for phase, seed, cells in blocks(stage) for c in cells]


def execution(phase, seed, slot, arm):
    for p, s, cells in blocks(CPU if phase == "speed-cpu" else FULL):
        if (p, s) == (phase, seed) and type(slot) is int and 0 <= slot < len(cells):
            name, expected_arm = cells[slot].split("-")
            if arm == expected_arm:
                return "native" if name == "fixed" else name
    raise ValueError("Unexpected race arm, seed or slot")


def check_inputs(phase, seed, manifest, order, gpu):
    cpu = phase == "speed-cpu"
    plan = diagnostic.PLANS[diagnostic.CPU if cpu else diagnostic.GPU]
    expected = PLAN["cpu_order_sha256"] if cpu else next(
        b["order_sha256"] for b in PLAN["blocks"] if b["seed"] == seed)
    hardware_ok = gpu is None if cpu else gpu and gpu["name"] == diagnostic.GPU_NAME and gpu["uuid"]
    if manifest != plan["manifest_sha256"] or order != expected or not hardware_ok:
        raise ValueError("Unexpected manifest, order or GPU")


def check_execution(meta, rows, cell, slot):
    phase = meta["phase"]
    mode = execution(phase, meta["seed"], slot, meta["arm"])
    detail = meta["graph_race"]
    if (detail["mode"] != mode or type(detail["slot"]) is not int or detail["slot"] != slot
            or cell != f"{'fixed' if mode == 'native' else mode}-{meta['arm']}"):
        raise ValueError("Execution mode or order mismatch")
    gpu_graph = mode == "graph"
    plan = diagnostic.PLANS[diagnostic.CPU if phase == "speed-cpu" else diagnostic.GPU]
    for r in rows:
        expected = max(0, r["step"] - plan["warmup"]) if gpu_graph else 0
        if (type(r["training_replays"]) is not int or r["training_replays"] != expected
                or not diagnostic.number(r["val_loss"], positive=True)
                or not diagnostic.number(r["train_s"]) or not diagnostic.number(r["wall_s"])
                or any(type(r[k]) is not int for k in ("step", "train_tokens", "input_positions", "val_tokens"))):
            raise ValueError("Invalid timing, counts or missing graph replays")
    for prev, row in zip(rows, rows[1:]):
        if row["wall_s"] - prev["wall_s"] <= row["train_s"] - prev["train_s"]:
            raise ValueError("Missing validation time")
    if mode == "native":
        if set(detail) != {"mode", "slot"}:
            raise ValueError("Unexpected native capture data")
        return
    smoke = phase != "speed-confirm"
    if (not diagnostic.number(detail["capture_ms"], positive=gpu_graph)
            or (not gpu_graph and detail["capture_ms"] != 0)
            or detail["capture_ms"] >= 1000 * rows[1]["train_s"]
            or type(detail["training_replays"]) is not int or detail["training_replays"] != rows[-1]["training_replays"]
            or type(detail["probe_replays"]) is not int or detail["probe_replays"] != (4 if gpu_graph and smoke else 0)):
        raise ValueError("Invalid capture or replay evidence")
    if smoke:
        diagnostic.check_probes(detail["probes"], plan)
    elif detail["probes"] != []:
        raise ValueError("Probes must stay outside confirmation")


def check_cell(path, phase, seed, cell, slot, revision=None):
    meta, rows = read_run(path)
    arm = cell.split("-")[1]
    if (meta["phase"], meta["seed"], meta["layout"], meta["arm"], meta["matrix_lr"], meta["updates"]) != (
            phase, seed, "fixed", arm, speedrun.PLAN["rates"][arm], speedrun.steps(phase, seed)):
        raise ValueError("Unexpected race cell")
    if (not re.fullmatch("[0-9a-f]{40}", meta["git_sha"]) or (revision and meta["git_sha"] != revision)
            or meta["code_hashes"] != {name: digest(HERE / name) for name in SOURCES}
            or meta["protocol_sha256"] != fingerprint(speedrun.CONFIG)
            or any(not re.fullmatch("[0-9a-f]{64}", meta[k]) for k in ("initial_sha256", "final_sha256"))
            or meta["initial_sha256"] == meta["final_sha256"] or "timeline_sha256" in meta or "smoke_ms" in meta):
        raise ValueError("Unexpected source, weights or instrumentation")
    versions = meta["versions"]
    if (versions["torch"].split("+")[0] != "2.9.0" or versions["transformers"] != "5.10.1"
            or versions["numpy"] != "2.2.6" or (phase != "speed-cpu" and versions["cuda"] != "12.8")):
        raise ValueError("Unexpected training runtime")
    check_inputs(phase, seed, meta["manifest_sha256"], meta["order_sha256"], meta["gpu"])
    if phase == "speed-cpu":
        check_parameters(meta["parameters"], speedrun.CONFIG)
        if (meta["device"], meta["dtype"], meta["batch"], meta["microbatch"], meta["sequence_length"],
                meta["eval_every"], meta["sdpa"], meta["data_kind"], meta["split"], meta["val_documents"]) != (
                "cpu", "fp32", 4, 2, 32, 1, "MATH", "fixture", "eval", 5):
            raise ValueError("Invalid CPU fixture")
    else:
        check_protocol(meta, speedrun.CONFIG, "eval")
        counts = json.dumps([[r["train_tokens"], r["val_tokens"]] for r in rows]).encode()
        block = next(b for b in PLAN["blocks"] if b["seed"] == seed)
        if (hashlib.sha256(counts).hexdigest() != block["counts_sha256"]
                or rows[0]["val_loss"] <= speedrun.PLAN["target_ce"]
                or type(meta["peak_vram_bytes"]) is not int
                or not 0 < meta["peak_vram_bytes"] <= meta["gpu"]["memory_bytes"]):
            raise ValueError("Unexpected token workload, starting loss or VRAM")
    speedrun.check_positions(meta, rows)
    check_execution(meta, rows, cell, slot)
    return meta, rows


def check_block(root, phase, seed, cells, revision=None):
    runs = {cell: check_cell(root / phase / str(seed) / cell, phase, seed, cell, i, revision)
            for i, cell in enumerate(cells)}
    candidate = "static-muon" if phase == "speed-cpu" else G
    for cell in (M, candidate):
        check_pair(runs[A], runs[cell])
    if runs[M][0]["optimizer_settings"] != runs[candidate][0]["optimizer_settings"]:
        raise ValueError("Changed Muon settings")
    if phase != "speed-confirm":
        plan = diagnostic.PLANS[diagnostic.CPU if phase == "speed-cpu" else diagnostic.GPU]
        if abs(runs[M][1][-1]["val_loss"] - runs[candidate][1][-1]["val_loss"]) > plan["eval_atol"]:
            raise ValueError("Validation loss drift in Muon check")
    return runs


def measure(run, scored):
    meta, rows = run
    result = speedrun.measure(run, scored)
    result.pop("smoke_ms")
    hit = result["first_hit"]
    if hit and hit["status"] == "reached":
        i = hit["update"] // meta["eval_every"]
        hit.update(ce=rows[i]["val_loss"], previous_ce=rows[i - 1]["val_loss"], previous_update=rows[i - 1]["step"])
    return dict(result, execution=meta["graph_race"])


def score(records):
    if [r["seed"] for r in records] != speedrun.CONFIG["confirmation_seeds"]:
        raise ValueError("All four paired seeds are required")
    comparisons = {key: speedrun.comparison(records, base, candidate) for key, base, candidate in (
        ("overall", A, G), ("optimizer", A, M), ("graph_path", M, G))}
    score_pct = comparisons["overall"]["score_pct"]
    complete = all(item["score_pct"] is not None for item in comparisons.values())
    status = "incomplete" if not complete else (
        "goal_reached" if score_pct >= speedrun.PLAN["goal_pct"] else "below_goal")
    return dict(comparisons=comparisons, status=status)


def summarize(root, stage, revision=None):
    expected = diagnostic.PLANS[diagnostic.CPU if stage == CPU else diagnostic.GPU]["manifest_sha256"]
    if digest(root / "manifest.json") != expected:
        raise ValueError("Wrong data manifest")
    records, identity = [], None
    for phase, seed, cells in blocks(stage):
        runs = check_block(root, phase, seed, cells, revision)
        meta = runs[A][0]
        current = [meta[k] for k in ("gpu", "git_sha", "versions", "code_hashes", "manifest_sha256")]
        if identity is not None and identity != current:
            raise ValueError("Environment changed between seeds")
        identity = current
        records.append(dict(seed=seed, order=list(cells), cells={
            cell: measure(runs[cell], phase == "speed-confirm") for cell in cells}))
    result = dict(stage=stage, plan=speedrun.PLAN, checks=records[0], confirmations=records[1:], status="unscored")
    if stage == FULL:
        result.update(score(records[1:]))
    return result


def verify(root, stage, revision=None):
    names = {"manifest.json", "speedrun.json"} | {f"{p}/{f}" for p in paths(stage) for f in ("run.json", "eval.jsonl")}
    if (any(p.is_symlink() for p in root.rglob("*")) or
            {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} != names):
        raise ValueError("Unexpected or missing race receipts")
    summary = summarize(root, stage, revision)
    saved = json.loads((root / "speedrun.json").read_text())
    if fingerprint(summary) != fingerprint(saved):
        raise ValueError("Speedrun summary does not reproduce")
    return summary


def run_stage(stage, cache, out):
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(cache / "manifest.json", out / "manifest.json")
    for phase, seed, cells in blocks(stage):
        for slot, cell in enumerate(cells):
            subprocess.run([sys.executable, str(HERE / "train.py"), "--protocol", "dense115m", "--phase", phase,
                            "--arm", cell.split("-")[1], "--layout", "fixed", "--seed", str(seed),
                            "--graph-race-slot", str(slot), "--cache", str(cache),
                            "--output", str(out / phase / str(seed) / cell)], check=True)
        check_block(out, phase, seed, cells)
    summary = summarize(out, stage)
    (out / "speedrun.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    verify(out, stage)
    return dict(stage=stage, status=summary["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--revision")
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.stage, args.revision), indent=2, allow_nan=False))
