"""Unscored fixed-shape Muon diagnostic. The controller and offline verifier use only stdlib."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import sys

import speedrun
from protocol import HERE, P, fingerprint

CPU, GPU = "cpu-graph-115m", "graph-115m"
PLANS = json.loads((HERE / "configs/graph.json").read_text())
MODES = ("native", "hoisted", "static", "graph")
GPU_NAME = "NVIDIA GeForce RTX 4090"
SEED = 42
PARAMETERS = 115_533_888
FILES = ("graph_worker.py", "speedrun_graph.py", "train.py", "protocol.py", "speedrun.py",
         "run.py", "prepare_data.py", "configs/protocol.json", "configs/extended.json",
         "configs/dense115m.json", "configs/splits.json", "configs/speedrun.json", "configs/graph.json")


def schedule(stage):
    if stage == CPU:
        return [MODES[:3]]
    if stage != GPU:
        raise ValueError("Unknown graph diagnostic")
    return [tuple(MODES[i] for i in row) for row in speedrun.ORDERS]


def paths(stage):
    return [f"block-{b}/{mode}/run.json" for b, modes in enumerate(schedule(stage)) for mode in modes]


def gpu_archive_files():
    return {"manifest.json", "graph.json", *paths(GPU)}


def provenance(stage):
    if fingerprint(speedrun.CONFIG) != speedrun.PLAN["dense115m_sha256"]:
        raise ValueError("Changed training protocol")
    return dict(stage=stage, seed=SEED, layout="fixed", optimizer="muon",
                matrix_lr=speedrun.PLAN["rates"]["muon"], aux_lr=P["aux_lr"],
                protocol_sha256=fingerprint(speedrun.CONFIG), plan=PLANS[stage],
                code={name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in FILES})


def number(x, *, positive=False):
    return type(x) in (int, float) and math.isfinite(x) and (x > 0 if positive else x >= 0)


def check_probes(probes, plan):
    # A/B/A catches captured constants and accumulation leaks. Recheck A after training.
    if (len(probes) != 4 or any(type(p["batch"]) is not int for p in probes)
            or [p["batch"] for p in probes] != [0, 1, 0, 0]):
        raise ValueError("Missing changing-input or updated-weight probe")
    for p in probes:
        if (p["parameters"] != PARAMETERS or not number(p["native_ce"], positive=True)
                or not number(p["candidate_ce"], positive=True)
                or abs(p["native_ce"] - p["candidate_ce"]) > plan["loss_atol"]
                or not number(p["delta_l2"]) or not number(p["native_l2"], positive=True)
                or p["delta_l2"] / p["native_l2"] > plan["grad_rtol"]):
            raise ValueError("Invalid loss or pre-clip gradient comparison")


def timing(row, plan, gpu):
    data = row["timing"]
    if not gpu:
        if data is not None:
            raise ValueError("CPU cannot report GPU timings")
        return None
    graph = row["mode"] == "graph"
    if (not number(data["wall_ms"], positive=True)
            or not number(data["capture_ms"], positive=graph)
            or (not graph and data["capture_ms"] != 0)
            or type(data["peak_bytes"]) is not int or not 0 < data["peak_bytes"] <= row["gpu"]["memory_bytes"]
            or len(data["events_ms"]) != plan["samples"]
            or any(not isinstance(pair, list) or len(pair) != 2 or not all(number(x, positive=True) for x in pair)
                   for pair in data["events_ms"])):
        raise ValueError("Incomplete graph timing")
    # The two intervals in each update share an endpoint on ONE stream.
    # They fit inside the synchronized wall window, which may include host gaps.
    # Compare totals before converting to per-update means. Never sum profiler spans.
    stream_ms = math.fsum(t for pair in data["events_ms"] for t in pair)
    if stream_ms > data["wall_ms"] + max(0.1, 0.001 * data["wall_ms"]):
        raise ValueError("Serial CUDA events exceed synchronized wall time")
    first, last = zip(*data["events_ms"])
    return dict(wall_ms=data["wall_ms"] / plan["samples"], input_fwbw_ms=mean(first),
                clip_step_reset_ms=mean(last), capture_ms=data["capture_ms"], peak_bytes=data["peak_bytes"])


def comparisons(blocks):
    results = {}
    for a, b in (("native", "hoisted"), ("hoisted", "static"), ("static", "graph"), ("native", "graph")):
        pairs = [(block[a], block[b]) for block in blocks]
        signed = [100 * (1 - y["wall_ms"] / x["wall_ms"]) for x, y in pairs]
        results[f"{b}_vs_{a}"] = dict(signed_wall_pct=signed, median_pct=median(signed),
                                      mean_pct=mean(signed), wins=sum(s > 0 for s in signed))
    return results


def summarize(root, stage, revision=None, manifest=None, *, cells_only=False):
    plan = PLANS[stage]
    gpu = stage == GPU
    expected = provenance(stage)
    if cells_only and not gpu:
        raise ValueError("Cell-only inspection is for GPU diagnostics")
    source = root / "manifest.json"
    if source.exists():
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        if manifest is not None and manifest != actual:
            raise ValueError("Changed manifest")
        manifest = actual
    elif gpu and not cells_only:
        raise ValueError("Missing manifest.json for GPU verification")
    if manifest is not None and manifest != plan["manifest_sha256"]:
        raise ValueError("Unexpected transferred manifest")
    expected_paths = paths(stage)
    if sorted(p.relative_to(root).as_posix() for p in root.rglob("run.json")) != sorted(expected_paths):
        raise ValueError("Unexpected or missing diagnostic cells")
    common = None
    blocks, deltas, probes, hashes = [], [], [], {}
    for i, modes in enumerate(schedule(stage)):
        times, losses, final_hashes = {}, {}, set()
        for j, mode in enumerate(modes):
            key = f"block-{i}/{mode}/run.json"
            raw = (root / key).read_bytes()
            hashes[key] = hashlib.sha256(raw).hexdigest()
            r = json.loads(raw)
            if (any(type(r[k]) is not int for k in ("block", "slot", "measured_replays", "parameters"))
                    or (r["block"], r["slot"], r["mode"]) != (i, j, mode)
                    or r["provenance"] != expected or not re.fullmatch("[0-9a-f]{40}", r["git_sha"])
                    or (revision is not None and r["git_sha"] != revision)
                    or r["manifest_sha256"] != plan["manifest_sha256"] or r["order_sha256"] != plan["order_sha256"]
                    or r["parameters"] != PARAMETERS or r["initial_sha256"] == r["final_sha256"]
                    or not all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in ("initial_sha256", "final_sha256"))
                    or (r["device"], r["sdpa"], r["dtype"]) != (
                        ("cuda", "FLASH_ATTENTION", "bf16") if gpu else ("cpu", "MATH", "fp32"))
                    or r["measured_replays"] != (plan["samples"] if mode == "graph" else 0)
                    or not number(r["eval_ce"], positive=True)):
                raise ValueError("Wrong cell identity, training data, replay count or evaluation")
            hw = r["gpu"]
            versions = r["versions"]
            if ((gpu and (not hw or hw["name"] != GPU_NAME or not hw["uuid"] or not versions["cuda"]))
                    or (not gpu and hw is not None)
                    or versions["torch"].split("+")[0] != "2.9.0" or versions["transformers"] != "5.10.1"
                    or versions["numpy"] != "2.2.6"):
                raise ValueError("Invalid device or runtime")
            counts = r["targets"]
            if (len(counts) != plan["warmup"] + plan["samples"] or counts[0] == counts[1]
                    or any(len(row) != plan["batch"] // plan["micro"] for row in counts)
                    or any(type(c) is not int or not plan["micro"] <= c <= plan["micro"] * (plan["width"] - 1)
                           for row in counts for c in row)
                    or sum(map(sum, counts)) != plan["targets"]):
                raise ValueError("Invalid microbatch target counts")
            identity = (r["git_sha"], hw, versions, r["initial_sha256"], counts)
            if common is not None and identity != common:
                raise ValueError("Different source, hardware, weights or batches across arms")
            common = identity
            check_probes(r["probes"], plan)
            probes.extend(r["probes"])
            final_hashes.add(r["final_sha256"])
            losses[mode] = r["eval_ce"]
            times[mode] = timing(r, plan, gpu)
        # Compare only within the same FP32 CPU run. Other CPUs can round differently.
        if not gpu and len(final_hashes) != 1:
            raise ValueError("CPU arms ended at different weights")
        delta = {m: v - losses["native"] for m, v in losses.items()}
        if any(abs(d) > plan["eval_atol"] for d in delta.values()):
            raise ValueError("Final validation loss drift")
        deltas.append(delta)
        blocks.append(times)
    if cells_only:
        return dict(stage=stage, status="unscored", verification="cells_only",
                    cuda_graph_verified=False, checked_cells=len(hashes), timings=None, comparisons=None)
    return dict(stage=stage, status="unscored", cuda_graph_verified=gpu,
                hashes=hashes, eval_delta_vs_native=deltas,
                max_loss_error=max(abs(p["candidate_ce"] - p["native_ce"]) for p in probes),
                max_relative_gradient_error=max(p["delta_l2"] / p["native_l2"] for p in probes),
                timings=blocks if gpu else None, comparisons=comparisons(blocks) if gpu else None)


def verify(root, stage, revision=None, manifest=None):
    if stage == GPU:
        files = set()
        for path in root.rglob("*"):
            if path.is_symlink():
                raise ValueError("Unexpected symlink in GPU archive")
            if not path.is_dir():
                files.add(path.relative_to(root).as_posix())
        if files != gpu_archive_files():
            raise ValueError("Expected manifest.json, graph.json and exactly 16 GPU cells")
    result = summarize(root, stage, revision, manifest)
    if result != json.loads((root / "graph.json").read_text()):
        raise ValueError("Graph summary does not reproduce")
    return result


def run_stage(stage, cache, out):
    out.mkdir(parents=True, exist_ok=False)
    if stage == GPU:
        # Keep standalone GPU output as reproducible as a controller download.
        raw = (cache / "manifest.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != PLANS[stage]["manifest_sha256"]:
            raise ValueError("Unexpected graph data manifest")
        (out / "manifest.json").write_bytes(raw)
    for block, modes in enumerate(schedule(stage)):
        for slot, mode in enumerate(modes):
            print(f"Diagnostic block {block}, slot {slot}, mode {mode}", flush=True)
            subprocess.run([sys.executable, str(HERE / "graph_worker.py"), "--stage", stage,
                            "--cache", str(cache), "--output", str(out), "--block", str(block),
                            "--slot", str(slot)], check=True)
    result = summarize(out, stage)
    (out / "graph.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--stage", choices=PLANS, required=True)
    parser.add_argument("--cells-only", action="store_true",
                        help="inspect 16 GPU cells without accepting an archive or reporting speed")
    args = parser.parse_args()
    if args.cells_only:
        result = summarize(args.results, args.stage, cells_only=True)
    else:
        result = verify(args.results, args.stage)
    print(json.dumps(result, indent=2, allow_nan=False))
