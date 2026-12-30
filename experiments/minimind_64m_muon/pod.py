"""Read-only RunPod preflight and explicit, single-allocation MiniMind execution."""
import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import sys
import tempfile
import time
from urllib.parse import quote

import graph_race
import speedrun
import speedrun_graph
from protocol import GPU_STAGES, HERE, P, STUDIES, fingerprint
from report import ARMS, check_protocol, paired_summary, read_run, screen_name, summarize

REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))
from runpod.qwen.provider import REPOSITORY, Runpod, budget, finite, identity, request, require_unmounted


PROGRESS = {speedrun.FULL: speedrun, graph_race.FULL: graph_race}
OUT = Path("minimind-evidence")
IMAGE = json.loads((REPO_ROOT / "runpod/pod-template.json").read_text())["container_image"]
GPU = "NVIDIA GeForce RTX 4090"
MAX_RATE, EXTRAS, CLEANUP_S = 2.0, 1.0, 300


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def work_seconds(usd, minutes, rate):
    if not finite(usd, .01) or type(minutes) is not int or not 1 <= minutes <= 300 or not finite(rate, .001) or rate > MAX_RATE:
        raise ValueError("Invalid allowance, minute cap or quote")
    seconds = min(60 * minutes, math.floor(3600 * (usd - EXTRAS) / rate)) - CLEANUP_S
    if seconds <= 0:
        raise ValueError("Allowance does not cover allocation and cleanup")
    return seconds


def preflight(api, usd, minutes):
    if any(p.get("env", {}).get("BENCH_OWNER") == REPOSITORY for p in api.listing("/pods", "pods")):
        raise RuntimeError("An allocation for this repository is already present")
    catalog = api.call("/catalog/gpus/" + quote(GPU, safe="") +
                       "?include=AVAILABILITY&product=POD&cloud=SECURE&count=1&minCudaVersion=12.8")
    regions = [r["id"] for r in catalog.get("dataCenters", []) if r.get("availability") in {"LOW", "MEDIUM", "HIGH"}]
    if not regions:
        raise RuntimeError("No eligible secure RTX 4090 placement")
    rate = catalog.get("price", {}).get("secure")
    seconds = work_seconds(usd, minutes, rate)
    if os.environ.get("MINIMIND_STAGE") == graph_race.FULL:
        print(f"RTX 4090 | eligible regions {len(regions)} | USD {rate}/h | work window {seconds}s", flush=True)
    return dict(rate=rate, gpu=GPU, requested_regions=regions, min_cuda="12.8", image=IMAGE,
                total_usd=usd, total_minutes=minutes, max_work_s=seconds, cleanup_reserve_s=CLEANUP_S,
                extras_reserve_usd=EXTRAS, budget=budget(api, reserve=usd, horizon_minutes=minutes))


def cleanup(api, owner):
    path = OUT / "allocation.json"
    if not path.exists():
        return
    state = json.loads(path.read_text())
    if state["owner"] != owner or state["sha"] != os.environ["GITHUB_SHA"] or state["image"] != IMAGE:
        raise RuntimeError("Cleanup identity mismatch")
    pod_id = state.get("pod_id")
    empty = 0
    issued = False
    for _ in range(16):
        inventory = api.listing("/pods", "pods")
        matches = [p for p in inventory if p.get("name") == owner or (pod_id and p.get("id") == pod_id)]
        if not matches:
            empty += 1
            if pod_id and empty >= 2:
                seconds = time.time() - state["start"]
                save(OUT / "cleanup.json", dict(pod_id=pod_id, absent=True, successive_absent_reads=empty,
                                               allocation_elapsed_s=seconds, estimated_compute_usd=seconds * state["rate"] / 3600))
                return
        else:
            empty = 0
            p = matches[0]
            env = p.get("env", {})
            if (len(matches) != 1 or p.get("name") != owner or p.get("image") != IMAGE
                    or env.get("BENCH_OWNER") != REPOSITORY or env.get("BENCH_RUN") != owner
                    or env.get("MINIMIND_SHA") != state["sha"] or (pod_id and p["id"] != pod_id)
                    or not re.fullmatch(r"[A-Za-z0-9_-]+", p["id"])):
                raise RuntimeError("Provider ownership check failed")
            require_unmounted(inventory, p)
            pod_id = p["id"]
            if not issued:
                state["pod_id"] = pod_id
                save(path, state)
                api.call("/pods/" + pod_id, "DELETE")
                issued = True
        time.sleep(4)
    raise RuntimeError("Pod identity or deletion remains unverified; reconcile before any retry")


def receive(result, stage, sha):
    config = STUDIES[GPU_STAGES[stage]]
    folder = OUT / "results"
    folder.mkdir()
    files = result["files"]
    if stage == speedrun_graph.GPU:
        expected = speedrun_graph.gpu_archive_files()
        manifest_sha = read_files(folder, files, expected)
        speedrun_graph.verify(folder, stage, sha, manifest_sha)
        save(OUT / "checksums.json", {name: files[name]["sha256"] for name in sorted(expected)})
        return
    race = stage in (*PROGRESS, speedrun.SMOKE, speedrun.PROFILE)
    expected = {"manifest.json", "speedrun.json" if race else "pair.json"}
    runs = PROGRESS.get(stage, speedrun).paths(stage) if race else [f"smoke/{arm}" for arm in ARMS]
    if stage in STUDIES:
        expected.update(("frozen.json", "report.json", "paired.csv", "validation-loss.png"))
        runs += [f"screen/{screen_name(arm, rate)}" for arm in ARMS for rate in config[arm + "_rates"]] + ["reference"]
        runs += [f"confirm/{arm}-{s}" for s in config["confirmation_seeds"] for arm in ARMS]
    expected.update(f"{r}/{file}" for r in runs for file in ("run.json", "eval.jsonl"))
    if stage == speedrun.PROFILE:
        expected.update(f"{r}/timeline.json" for r in runs)
    manifest_sha = read_files(folder, files, expected)
    if race:
        if stage == graph_race.FULL:
            graph_race.verify(folder, stage, sha)
        else:
            summary = speedrun.summarize(folder, stage, sha, manifest_sha, GPU)
            if summary != json.loads((folder / "speedrun.json").read_text()):
                raise ValueError("Returned speedrun report does not reproduce")
        partial = OUT / "partial"
        if stage in PROGRESS and partial.is_dir():
            saved = json.loads((partial / "unscored.json").read_text())
            n = saved["completed"]
            names = {"manifest.json"} | {f"{r}/{f}" for r in runs[:n] for f in ("run.json", "eval.jsonl")}
            if (saved["sha"] != sha or saved["status"] != "partial_unscored" or not 0 < n <= len(runs)
                    or names != set(saved["checksums"]) or partial.is_symlink()
                    or any(p.is_symlink() or (not p.is_dir() and p.relative_to(partial).as_posix()
                                             not in names | {"unscored.json"}) for p in partial.rglob("*"))):
                raise ValueError("Unexpected contents in partial results")
            for name, h in saved["checksums"].items():
                if files[name]["sha256"] != h or hashlib.sha256((partial / name).read_bytes()).hexdigest() != h:
                    raise ValueError("Previously verified trajectory changed")
            shutil.rmtree(partial)
        save(OUT / "checksums.json", {name: files[name]["sha256"] for name in sorted(expected)})
        return
    validate_study(folder, stage, sha, manifest_sha, config)
    save(OUT / "checksums.json", {name: files[name]["sha256"] for name in sorted(expected)})


def read_files(folder, files, expected):
    if set(files) != expected:
        raise ValueError("Unexpected or missing evidence files")
    for name in sorted(expected):
        rec = files[name]
        data = base64.b64decode(rec["data"], validate=True)
        if hashlib.sha256(data).hexdigest() != rec["sha256"]:
            raise ValueError("Transferred artifact checksum mismatch")
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest_sha = hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest()
    if (manifest["kind"] != "official" or manifest["dataset_sha256"] != P["dataset_sha256"]
            or manifest["protocol_sha256"] != fingerprint(P) or manifest["model_revision"] != P["model_revision"]
            or manifest["dataset_revision"] != P["dataset_revision"] or manifest["sequence_length"] != P["sequence_length"]
            or manifest["splits"] != json.loads((HERE / "configs/splits.json").read_text())):
        raise ValueError("Unexpected data provenance")
    return manifest_sha


def validate_study(folder, stage, sha, manifest_sha, config):
    arms = [read_run(folder / "smoke" / name) for name in ARMS]
    if paired_summary(*arms) != json.loads((folder / "pair.json").read_text()):
        raise ValueError("Smoke summary differs from the raw traces")
    for meta, _ in arms:
        check_protocol(meta, config, "eval")
        if (meta["phase"], meta["updates"], meta["seed"], meta["git_sha"], meta["device"], meta["manifest_sha256"]) != (
                "smoke", P["smoke_updates"], 42, sha, "cuda", manifest_sha) or "4090" not in meta["gpu"]["name"]:
            raise ValueError("Unexpected smoke provenance")
    if stage in STUDIES:
        ref, _ = read_run(folder / "reference")
        if any(ref[k] != arms[0][0][k] for k in ("git_sha", "manifest_sha256", "gpu", "code_hashes", "versions",
                                                   "dtype", "sdpa", "parameters")):
            raise ValueError("Study provenance differs from smoke")
        summary, _ = summarize(folder, config)
        if summary != json.loads((folder / "report.json").read_text()):
            raise ValueError("Returned study report does not reproduce")


def receive_progress(response, offset, sha, stage=speedrun.FULL):
    """Validate contiguous completed arms before advancing the controller's cursor."""
    count, files = response["completed"], response["pending"]
    runs = PROGRESS[stage].paths(stage)
    if (response["offset"] != offset or type(count) is not int or not offset <= count <= len(runs)
            or response["stage"] != stage or response["commit"] != sha):
        raise ValueError("Invalid speedrun progress")
    if count == offset:
        if files:
            raise ValueError("Unexpected replay at acknowledged offset")
        return offset
    fresh = runs[offset:count]
    expected = {"manifest.json"} | {f"{r}/{f}" for r in fresh for f in ("run.json", "eval.jsonl")}
    partial = OUT / "partial"
    marker = partial / "unscored.json"
    previous = json.loads(marker.read_text()) if offset else {"checksums": {}, "completed": 0, "sha": sha}
    if previous["completed"] != offset or previous["sha"] != sha:
        raise ValueError("Partial state is out of sequence")
    checksums = previous["checksums"]
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        folder = Path(temp)
        manifest_sha = read_files(folder, files, expected)
        if offset and checksums["manifest.json"] != manifest_sha:
            raise ValueError("Data changed during the transfer")
        gpu = previous.get("gpu_uuid")
        for name in fresh:
            phase, seed, cell = name.split("/")
            if stage == graph_race.FULL:
                slot = next(cells.index(cell) for p, s, cells in graph_race.blocks(stage) if (p, s) == (phase, int(seed)))
                meta, _ = graph_race.check_cell(folder / name, phase, int(seed), cell, slot, sha)
                if meta["manifest_sha256"] != manifest_sha:
                    raise ValueError("Partial race manifest mismatch")
            else:
                layout, arm = cell.split("-")
                meta, rows = read_run(folder / name)
                check_protocol(meta, speedrun.CONFIG, "eval")
                speedrun.check_positions(meta, rows)
                if ((meta["phase"], meta["seed"], meta["layout"], meta["arm"], meta["matrix_lr"], meta["updates"],
                     meta["git_sha"], meta["manifest_sha256"], meta["gpu"]["name"]) !=
                        (phase, int(seed), layout, arm, speedrun.PLAN["rates"][arm], speedrun.steps(phase, int(seed)),
                         sha, manifest_sha, GPU)):
                    raise ValueError("Partial trajectory provenance mismatch")
            gpu = gpu or meta["gpu"]["uuid"]
            if not gpu or meta["gpu"]["uuid"] != gpu:
                raise ValueError("GPU changed during the transfer")
        partial.mkdir(exist_ok=bool(offset))
        for name in expected:
            path = partial / name
            path.parent.mkdir(parents=True, exist_ok=True)
            (folder / name).replace(path)
            checksums[name] = files[name]["sha256"]
        save(marker, dict(status="partial_unscored", completed=count, checksums=checksums, gpu_uuid=gpu, sha=sha))
    return count


def record_graph_failure(response):
    """Derive the last boundary from the frozen schedule, even on an incomplete run."""
    names = speedrun_graph.paths(speedrun_graph.GPU)
    n, hint = response.get("completed"), response.get("hint")
    if type(n) is not int or not 0 <= n <= len(names):
        return "unknown cell"
    if hint not in ("memory", "capture", "replay", "parity", "validation", "killed"):
        hint = "unknown"
    boundary = names[n].removesuffix("/run.json") if n < len(names) else "summary or transfer"
    save(OUT / "graph-failure.json", dict(status="failed_unscored", completed=n,
                                          first_missing=boundary, hint=hint))
    return f"{boundary} ({hint})"


def launch(api, owner, sha, stage, offer):
    token = secrets.token_urlsafe(32)
    state = dict(offer, start=time.time(), owner=owner, sha=sha, stage=stage)
    save(OUT / "allocation.json", state)
    command = (f"git init -q /tmp/mm-code && cd /tmp/mm-code && git fetch -q --depth 1 "
               f"https://github.com/{REPOSITORY}.git {sha} && git checkout -q FETCH_HEAD && "
               "exec /opt/venv/bin/python experiments/minimind_64m_muon/pod_worker.py")
    body = dict(name=owner, image=IMAGE, cloud="SECURE", disk=45, startSsh=False, ports=["8888/http"],
                gpu=dict(id=GPU, count=1, minCudaVersion="12.8"), dataCenterIds=offer["requested_regions"],
                entrypoint=["/bin/bash", "-lc"], cmd=[command],
                env=dict(BENCH_OWNER=REPOSITORY, BENCH_RUN=owner, RESULT_TOKEN=token, MINIMIND_SHA=sha, MINIMIND_STAGE=stage))
    pod_id = api.call("/pods", "POST", body)["id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", pod_id):
        raise ValueError("Invalid Pod identity")
    state["pod_id"] = pod_id
    save(OUT / "allocation.json", state)
    detail = api.call("/pods/" + pod_id)
    if detail.get("gpu", {}).get("id") != GPU or detail.get("dataCenterId") not in offer["requested_regions"]:
        raise ValueError("Allocated hardware differs from approved offer")
    confirmed_rate = detail.get("cost")
    seconds = work_seconds(offer["total_usd"], offer["total_minutes"], confirmed_rate)
    state.update(rate=confirmed_rate, region=detail["dataCenterId"], max_work_s=seconds)
    save(OUT / "allocation.json", state)
    deadline = state["start"] + seconds
    progress = None
    offset = 0
    while time.time() + 30 < deadline:
        try:
            suffix = f"/{offset}" if stage in PROGRESS else ""
            response = request(f"https://{pod_id}-8888.proxy.runpod.net/result{suffix}", token=token)
        except RuntimeError:
            time.sleep(5)
            continue
        if response["commit"] != sha or response["pod"] != pod_id:
            raise ValueError("Worker identity mismatch")
        # Show only known phase labels and counters. Hold back all CE values until acceptance.
        phase = response.get("stage")
        if stage in PROGRESS and phase == stage and response["status"] in ("running", "failed"):
            offset = receive_progress(response, offset, sha, stage)
        if response["status"] == "running" and phase in ("dependencies", "prepare", stage):
            count = response.get("completed", 0)
            if type(count) is int and count >= 0 and (phase, count) != progress:
                progress = (phase, count)
                print(f"MiniMind {phase} | {count} completed trajectories", flush=True)
        if response["status"] == "passed":
            if response["stage"] != stage:
                raise ValueError("Unexpected worker stage")
            receive(response, stage, sha)
            return
        if response["status"] == "failed":
            failed = phase if phase in ("dependencies", "prepare", stage) else "unknown phase"
            if stage == phase == speedrun_graph.GPU:
                failed += " at " + record_graph_failure(response)
            raise RuntimeError(f"Worker failed in {failed}")
        time.sleep(6)
    raise TimeoutError("Work window expired; begin cleanup")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "launch", "cleanup"))
    args = parser.parse_args()
    stage = os.environ["MINIMIND_STAGE"]
    if stage not in GPU_STAGES:
        raise ValueError("Unknown MiniMind GPU stage")
    model = "115m" if GPU_STAGES[stage] == "dense115m" else "64m"
    owner = f"minimind{model}-" + identity()
    sha = os.environ["GITHUB_SHA"]
    if not re.fullmatch("[a-f0-9]{40}", sha):
        raise ValueError("Invalid source revision")
    api = Runpod()
    OUT.mkdir(exist_ok=True)
    if args.action == "cleanup":
        return cleanup(api, owner)
    offer = preflight(api, float(os.environ["MINIMIND_USD"]), int(os.environ["MINIMIND_MINUTES"]))
    save(OUT / "preflight.json", offer)
    if args.action == "launch":
        if (os.environ["GITHUB_REF"] != "refs/heads/main" or os.environ["GITHUB_RUN_ATTEMPT"] != "1"
                or os.environ.get("MINIMIND_CONFIRM_PAID") != "true"):
            raise ValueError("Expected a confirmed, first-attempt manual allocation from main")
        launch(api, owner, sha, stage, offer)


if __name__ == "__main__":
    main()
