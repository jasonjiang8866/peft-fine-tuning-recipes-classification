"""One budgeted manual allocation for the Qwen optimizer comparison."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import sys
import time
from urllib.parse import quote

from step_budget import first_crossing, verify_fixed_arm, verify_timed_arm
from profiles import (EQUAL_TIME, MATCHED_FIXED, PROBED_SCOPES, SWEEP, TRANSFER, TWO_B_SEEDS,
                      WEIGHT_SCOPES, profile, select_rate, stages_for, sweep_profile)
from weight_archive import accept_frame, declared_weights, verify_downloads
from provider import REPOSITORY, Runpod, budget, finite, identity, request, require_unmounted

OUT = Path("qwen-evidence")
WEIGHTS = Path("qwen-weights")
IMAGE = json.loads(Path("runpod/pod-template.json").read_text())["container_image"]
GPUS = ["NVIDIA GeForce RTX " + model for model in ("4090", "3090", "5090")]
RATE_CAP = 2.0
EXTRAS_USD = 1.0
CLEANUP_MINUTES = 5
OWNER = "qwen35-" + os.environ.get("GITHUB_RUN_ID", "")


def save(name, data):
    OUT.mkdir(exist_ok=True)
    p = OUT / name
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(p)


def select(api, gpus=GPUS):
    for gpu in gpus:
        catalog = api.call("/catalog/gpus/" + quote(gpu, safe="") +
                           "?include=AVAILABILITY&product=POD&cloud=SECURE&count=1&minCudaVersion=12.8")
        rate = catalog.get("price", {}).get("secure")
        regions = [r["id"] for r in catalog.get("dataCenters", [])
                   if r.get("availability") in {"LOW", "MEDIUM", "HIGH"}]
        if finite(rate, .001) and rate <= RATE_CAP and regions:
            return gpu, rate, regions
    raise RuntimeError("No approved card at or below $2/hour")


def cleanup(api):
    path = OUT / "allocation.json"
    if not path.exists():
        return
    state = json.loads(path.read_text())
    pod_id = state.get("pod_id")
    if (state.get("owner") != OWNER or state.get("image") != IMAGE
            or state["sha"] != os.environ["GITHUB_SHA"]
            or (pod_id is not None and not valid_id(pod_id))):
        raise RuntimeError("Cleanup identity mismatch")
    empty = 0
    issued = False
    for _ in range(16):
        try:
            inventory = api.listing("/pods", "pods")
        except RuntimeError:
            # A partial inventory interrupts the absence streak.
            empty = 0
            time.sleep(5)
            continue
        if any(not isinstance(p, dict) or not p.get("id") or not p.get("name") for p in inventory):
            raise RuntimeError("Incomplete Pod identity in inventory")
        pods = [p for p in inventory if p.get("name") == OWNER or (pod_id and p.get("id") == pod_id)]
        if not pods:
            empty += 1
            if pod_id and empty >= 2:
                ended = time.time()
                save("cleanup.json", dict(absent=True, name=OWNER, pod_id=pod_id, ended=ended,
                                          successive_absent_reads=empty, delete_requested=issued,
                                          estimated_gpu_usd=(ended - state["started"]) * state["rate"] / 3600))
                return
        else:
            empty = 0
            p = pods[0]
            env = p.get("env") or {}
            if (len(pods) != 1 or p.get("name") != OWNER or p.get("image") != IMAGE
                    or not isinstance(env, dict) or env.get("BENCH_OWNER") != REPOSITORY
                    or env.get("BENCH_RUN") != OWNER or env.get("MUON_SOURCE_COMMIT") != state["sha"]
                    or not valid_id(p.get("id")) or (pod_id and p["id"] != pod_id)):
                raise RuntimeError("Pod ownership mismatch")
            require_unmounted(inventory, p)
            if not issued:
                # POST may have timed out after allocating. Keep the recovered
                # identity even if DELETE also returns an ambiguous response.
                pod_id = p["id"]
                state["pod_id"] = pod_id
                save("allocation.json", state)
                issued = True
                try:
                    api.call("/pods/" + pod_id, "DELETE")
                except RuntimeError:
                    print("DELETE unconfirmed. Checking inventory without repeating DELETE.", flush=True)
        time.sleep(5)
    raise RuntimeError("Pod identity or absence unverified. Reconcile inventory before retrying.")


def valid_id(value):
    return isinstance(value, str) and re.fullmatch("[A-Za-z0-9_-]+", value) is not None


def horizon_minutes(scope):
    # The confirmed rate can be lower than the initial quote. Cover the entire
    # authorized window, including cleanup, before creating a Pod.
    if scope == TRANSFER:
        return 30
    if scope in (EQUAL_TIME, *PROBED_SCOPES):
        return 90
    return 110


def allocation_minutes(remaining, rate, scope=None):
    if not finite(remaining, .01) or remaining > 5 or not finite(rate, .001) or rate > RATE_CAP:
        raise ValueError("Invalid experiment allowance or hourly rate")
    if scope == TRANSFER and remaining > 2:
        raise ValueError("Transfer smoke allowance exceeds USD 2")
    if scope in (EQUAL_TIME, *PROBED_SCOPES) and remaining > 3:
        raise ValueError("Experiment allowance exceeds USD 3")
    limit = horizon_minutes(scope) - CLEANUP_MINUTES
    minutes = min(limit, math.floor((remaining - EXTRAS_USD) * 60 / rate) - CLEANUP_MINUTES)
    if minutes < 1:
        raise ValueError("Remaining allowance cannot fund allocation and cleanup")
    return minutes


def check_matched_capacity(result, deadline):
    files = result["files"]
    for mode in ("adamw", "muon"):
        probe = files.get(f"smoke/{mode}-42/smoke-speed.json")
        if probe:
            speed = json.loads(probe["text"])
            if not speed["passed"]:
                raise RuntimeError(f"Slow {mode} smoke steps: {speed['median_ms']:.0f} ms "
                                   f"exceeds {speed['limit_ms']:.0f} ms")
    if "smoke/work-window.json" in files and result["status"] == "running":
        window = json.loads(files["smoke/work-window.json"]["text"])
        # The confirmed hourly rate can shorten the window used by the worker.
        if window["checked_at"] + window["estimated_work_seconds"] > deadline:
            raise RuntimeError("Eight matched arms exceed the confirmed allocation window")


def verify_predictions(examples, predictions, metrics, count):
    # Source row IDs refer to the pinned AG News train or test split.
    if len(examples) != count or len(predictions) != count or len({x[0] for x in examples}) != count:
        raise ValueError("Missing or duplicate prediction rows")
    confusion = [[0] * 4 for _ in range(4)]
    for (row_id, label), (pred_id, pred_label, predicted) in zip(examples, predictions):
        if ((pred_id, pred_label) != (row_id, label) or type(row_id) is not int or row_id < 0
                or type(label) is not int or type(predicted) is not int
                or label not in range(4) or predicted not in range(4)):
            raise ValueError("Prediction example identity or class mismatch")
        confusion[label][predicted] += 1
    correct = sum(confusion[i][i] for i in range(4))
    weighted_f1 = 0.0
    for i, row in enumerate(confusion):
        support = sum(row)
        if support:
            weighted_f1 += support * 2 * row[i] / (support + sum(r[i] for r in confusion))
    if not (math.isclose(correct / count, metrics["eval_accuracy"], abs_tol=1e-10)
            and math.isclose(weighted_f1 / count, metrics["eval_f1"], abs_tol=1e-10)):
        raise ValueError("Prediction metrics disagree with Trainer")


def verify_snapshot(row, cfg, prefix, files, read):
    timed = row["timed_snapshot"]
    step, elapsed = first_crossing(row["step_time_ms"], cfg["snapshot_seconds"])
    if (timed["step"] != step or type(timed["step"]) is not type(step)
            or not math.isclose(timed["elapsed_seconds"], elapsed)):
        raise ValueError("Snapshot disagrees with first time crossing")
    hashes = row["snapshot_sha256"]
    expected = {str(row["global_steps"])}
    if step is not None:
        expected.add(str(step))
    if set(hashes) != expected or not all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values()):
        raise ValueError("Missing or unexpected weight snapshots")
    key = prefix + "/timed-predictions.json"
    if (key in files) != (step is not None) or ("validation" in timed) != (step is not None):
        raise ValueError("Timed evidence disagrees with target availability")
    if cfg.get("verify_transfer"):
        if step in (None, row["global_steps"]) or len(set(hashes.values())) != 2:
            raise ValueError("Transfer smoke requires two distinct snapshots")
        expected_rows = {str(step): read(key),
                         str(row["global_steps"]): read(prefix + "/predictions.json")["validation"]}
        if read(prefix + "/reload-predictions.json") != expected_rows:
            raise ValueError("Reloaded predictions disagree with recorded endpoints")
    if step is not None:
        pred = read(key)
        if not math.isfinite(timed["validation"]["eval_loss"]):
            raise ValueError("Nonfinite timed validation loss")
        verify_predictions(read("performance/validation-examples.json"), pred, timed["validation"], cfg["eval_samples"])
        if step == row["global_steps"] and (pred != read(prefix + "/predictions.json")["validation"]
                                            or timed["validation"] != row["validation"]):
            raise ValueError("Coincident endpoints disagree")


def verify(result, sha, pod, scope="all"):
    if result["commit"] != sha or result["pod"] != pod:
        raise ValueError("Worker provenance mismatch")
    files = result["files"]
    for item in files.values():
        if hashlib.sha256(item["text"].encode()).hexdigest() != item["sha256"]:
            raise ValueError("Result checksum mismatch")
    def read(key):
        return json.loads(files[key]["text"])
    shared_hashes = {}
    for stage in stages_for(scope):
        if scope == SWEEP:
            selected = select_rate(read) if stage == "confirmation" else None
            cfg = sweep_profile(stage, selected)
        else:
            cfg = profile(stage, scope)
        if read(f"{stage}/status.json")["status"] != "passed":
            raise ValueError("Incomplete suite")
        expected_hashes = read(f"{stage}/resolved-config.json")["data_sha256"]
        splits = cfg.get("eval_splits", ["test"])
        if (set(expected_hashes) != {"train", *splits}
                or not all(re.fullmatch("[0-9a-f]{64}", h) for h in expected_hashes.values())):
            raise ValueError("Missing dataset hash")
        if scope == SWEEP and stage != "smoke":
            for split, digest in expected_hashes.items():
                if shared_hashes.setdefault(split, digest) != digest:
                    raise ValueError("Data changed across sweep stages")
        for seed in cfg["seeds"]:
            for mode in cfg.get("modes", ("adamw", "muon")):
                prefix = f"{stage}/{mode}-{seed}"
                row = read(prefix + "/result.json")
                timed = "step_budget_seconds" in cfg
                eligible = verify_timed_arm(row, cfg) if timed else stage != "smoke" and scope != TRANSFER
                if (row["mode"] != mode or row["seed"] != seed or row["status"] != "passed"
                        or any(cfg[k] != row["config"][k] for k in cfg)
                        or (not timed and row["global_steps"] != cfg["max_steps"])
                        or row["config"]["data_sha256"] != expected_hashes
                        or row["performance_eligible"] is not eligible
                        or not row["integration"]["bf16_autocast_observed"]
                        or row["integration"]["int8_linear_layers"] < 1
                        or row["timing"]["timed_steps"] != row["global_steps"] - cfg["skip_steps"]):
                    raise ValueError("Incomplete training evidence: " + prefix)
                if scope in (*PROBED_SCOPES, TRANSFER) and stage == "performance":
                    verify_fixed_arm(row, cfg)
                    if scope in WEIGHT_SCOPES:
                        verify_snapshot(row, cfg, prefix, files, read)
                if scope == SWEEP or scope in TWO_B_SEEDS:
                    if ("test" in row) != ("test" in splits) or any(
                            not math.isfinite(row[split][key]) for split in splits
                            for key in ("eval_loss", "eval_accuracy", "eval_f1")):
                        raise ValueError("Unexpected sweep evaluation evidence")
                if cfg.get("save_predictions"):
                    predictions = read(prefix + "/predictions.json")
                    for split in splits:
                        verify_predictions(read(f"{stage}/{split}-examples.json"), predictions[split],
                                           row[split], cfg["eval_samples"])
                if stage == "smoke" and read(prefix + "-resumed/resume-comparison.json")["status"] != "passed":
                    raise ValueError("Resume comparison failed")


def run(api):
    if os.environ["GITHUB_RUN_ATTEMPT"] != "1":
        raise RuntimeError("Reconcile prior spend before retrying")
    sha = os.environ["GITHUB_SHA"]
    if not re.fullmatch("[0-9a-f]{40}", sha) or os.environ["GITHUB_REF"] != "refs/heads/main":
        raise ValueError("Expected reviewed main source")
    if any(p.get("env", {}).get("BENCH_OWNER") == REPOSITORY for p in api.listing("/pods","pods")):
        raise RuntimeError("An owned Pod already exists")
    scope = os.environ.get("QWEN_SCOPE", "all")
    if scope != SWEEP:
        profile(stages_for(scope)[-1], scope)
    remaining = float(os.environ["QWEN_REMAINING_USD"])
    gpu, rate, regions = select(api, GPUS[:1] if scope == SWEEP or scope in TWO_B_SEEDS else GPUS)
    minutes = allocation_minutes(remaining, rate, scope)
    save("budget.json", budget(api, reserve=remaining, horizon_minutes=horizon_minutes(scope)))
    state = dict(started=time.time(), owner=OWNER, gpu=gpu, rate=rate, regions=regions, image=IMAGE, sha=sha,
                 scope=scope, remaining_usd=remaining, allocation_minutes=minutes)
    # Match the reference region when currently available. The speed probe applies in every region.
    requested_regions = ["EUR-IS-2"] if scope == MATCHED_FIXED and "EUR-IS-2" in regions else regions
    state["requested_regions"] = requested_regions
    save("allocation.json", state)
    token = secrets.token_urlsafe(32)
    command = (f"git init -q /tmp/qwen && cd /tmp/qwen && git fetch -q --depth 1 "
               f"https://github.com/{REPOSITORY}.git {sha} && git checkout -q FETCH_HEAD && "
               f"test \"$(git rev-parse HEAD)\" = {sha} && exec /opt/venv/bin/python runpod/qwen/worker.py")
    body = dict(name=OWNER, image=IMAGE, cloud="SECURE", disk=45, startSsh=False,
                ports=["8888/http"], gpu=dict(id=gpu,count=1,minCudaVersion="12.8"),
                dataCenterIds=requested_regions, entrypoint=["/bin/bash","-lc"], cmd=[command],
                env=dict(BENCH_OWNER=REPOSITORY, BENCH_RUN=OWNER, RESULT_TOKEN=token,
                         RUNPOD_PYTHON="/opt/venv/bin/python", MUON_SOURCE_COMMIT=sha, QWEN_SCOPE=scope))
    if scope in PROBED_SCOPES:
        body["env"]["QWEN_WORK_DEADLINE"] = str(state["started"] + minutes * 60)
    pod = api.call("/pods", "POST", body)["id"]
    if not valid_id(pod):
        raise ValueError("Invalid Pod identity")
    state.update(pod_id=pod)
    save("allocation.json", state)
    detail = api.call("/pods/" + pod)
    if detail.get("gpu", {}).get("id") != gpu or not finite(detail.get("cost"), .001) or detail["cost"] > RATE_CAP:
        raise RuntimeError("Allocated GPU or rate outside approved bounds")
    state.update(rate=detail["cost"], region=detail["dataCenterId"])
    save("allocation.json", state)
    state["allocation_minutes"] = allocation_minutes(remaining, state["rate"], scope)
    save("allocation.json", state)
    deadline = state["started"] + state["allocation_minutes"] * 60
    stored_weights = {}
    last_progress = None
    last_poll_error = None
    while time.time() < deadline:
        try:
            result = request(f"https://{pod}-8888.proxy.runpod.net/result", token=token, limit=20_000_000)
        except RuntimeError as exc:
            last_poll_error = str(exc)
            time.sleep(15)
            continue
        last_poll_error = None
        frame = result.pop("weight_frame", None)
        expected_weights = {}
        if "files" in result:
            save("worker.json", result)
            if scope in WEIGHT_SCOPES:
                if (result["commit"], result["pod"]) != (sha, pod):
                    raise ValueError("Unexpected snapshot source")
                expected_weights = declared_weights(result["files"], scope)
                if any(expected_weights.get(name) != digest for name, digest in stored_weights.items()):
                    raise ValueError("Endpoint weight manifest changed during transfer")
                if frame is not None:
                    accept_frame(frame, expected_weights, stored_weights, WEIGHTS)
            if scope in PROBED_SCOPES:
                check_matched_capacity(result, deadline)
            progress = [result["stage"]]
            for path, record in sorted(result["files"].items()):
                if re.fullmatch(r"(performance|screen-[0-9]+|confirmation)/(adamw|muon)-[0-9]+/progress.json", path):
                    row = json.loads(record["text"])
                    progress.append((path.split("/")[1], row["phase"], row["step"]))
            if progress != last_progress:
                print("Qwen progress", progress, flush=True)
                last_progress = progress
        if result["status"] == "passed":
            if scope in WEIGHT_SCOPES and stored_weights != expected_weights:
                print(f"Verified {len(stored_weights)}/{len(expected_weights)} endpoint weight files", flush=True)
                time.sleep(1)
                continue
            verify(result, sha, pod, scope)
            if scope in WEIGHT_SCOPES:
                verify_downloads(WEIGHTS, expected_weights)
                save("weight-downloads.json", dict(scope=scope, sha256=expected_weights))
            return
        if result["status"] == "failed":
            raise RuntimeError("Worker failed; inspect worker.json")
        time.sleep(15)
    if last_poll_error:
        raise TimeoutError(f"Budgeted allocation window elapsed. Last poll: {last_poll_error}")
    raise TimeoutError("Budgeted allocation window elapsed; inspect latest worker snapshot")


if __name__ == "__main__":
    identity()
    api = Runpod()
    if sys.argv[1] == "cleanup":
        cleanup(api)
    elif sys.argv[1] == "run":
        run(api)
