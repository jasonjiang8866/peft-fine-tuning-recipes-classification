"""Manual, single-attempt W2 allocation. Only the controller sees the account key."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sys
import time
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "minimind_64m_muon"))
import pod
from runpod.qwen.provider import REPOSITORY, Runpod, finite, identity, request

PRIVATE = Path("w2-private")
OUT = Path("w2-evidence")
LOCK = json.loads((HERE / "lock.json").read_bytes())
GPU = "NVIDIA GeForce RTX 5090"
USD, MINUTES, RATE_LIMIT, RESERVE, CLEANUP = 3, 45, 2, 1, 300
WORK = MINUTES * 60 - CLEANUP
AUX = {"config.json", "generation_config.json", "merges.txt", "model.safetensors.index.json",
       "tokenizer.json", "tokenizer_config.json", "vocab.json"}


def check_price(rate):
    if not finite(rate, .001) or rate > RATE_LIMIT or rate * MINUTES / 60 + RESERVE > USD:
        raise ValueError("RTX 5090 quote outside the envelope")
    return rate


def account_guard(api):
    # Keep the shared monthly policy and independently require the REST daily total.
    pod.budget(api, reserve=USD)
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    data = api.call(f"/billing?bucketSize=day&lastN={today.day}")
    meta, rows = data["metadata"], data["records"]
    query = meta["query"]
    parse = datetime.fromisoformat
    if (not isinstance(rows, list) or data.get("pagination") or data.get("error") or data.get("errors")
            or query["bucketSize"] != "day" or parse(query["startTime"]) != today.replace(day=1)
            or parse(query["endTime"]) != today + timedelta(days=1)
            or type(meta["recordCount"]) is not int or meta["recordCount"] != len(rows)):
        raise RuntimeError("Billing interval incomplete")
    days = {}
    for row in rows:
        day = parse(row["startTime"])
        if (day in days or not today.replace(day=1) <= day <= today or day.time() != today.time()
                or day.utcoffset() != timedelta(0) or parse(row["endTime"]) != day + timedelta(days=1)
                or not finite(row["totalAmount"], -float("inf"))):
            raise RuntimeError("Invalid daily charge")
        days[day] = row["totalAmount"]
    total = meta["totals"]["totalAmount"]
    current = api.call("/account/limits")["spendRate"]["current"]
    if (not finite(total, -float("inf")) or abs(total-sum(days.values())) > 1e-9 or not finite(current)
            or sum(map(abs, days.values())) + current + USD > 500):
        raise RuntimeError("Unverified account headroom")


def capacity(catalog):
    """An unavailable configuration omits dataCenters. Unknown is never a placement."""
    levels = ("LOW", "MEDIUM", "HIGH")
    overall = catalog.get("availability")
    centers = catalog.get("dataCenters", [])
    if catalog.get("id") != GPU or overall not in (*levels, "NONE") or not isinstance(centers, list):
        raise RuntimeError("Invalid RTX 5090 availability receipt")
    observed = {}
    for center in centers:
        if (not isinstance(center, dict) or not isinstance(center.get("id"), str)
                or not re.fullmatch("[A-Za-z0-9_-]{1,64}", center["id"]) or center["id"] in observed
                or center.get("availability") not in (*levels, "NONE")):
            raise RuntimeError("Invalid placement record")
        observed[center["id"]] = center["availability"]
    regions = [key for key, level in observed.items() if level in levels]
    if bool(regions) != (overall in levels):
        raise RuntimeError("Overall availability and eligible placements disagree")
    return overall, regions


def preflight(api):
    if any((p.get("env") or {}).get("BENCH_OWNER") == REPOSITORY for p in api.listing("/pods", "pods")):
        raise RuntimeError("Repository allocation already present")
    account_guard(api)
    catalog = api.call("/catalog/gpus/" + quote(GPU, safe="") +
                       "?include=AVAILABILITY&product=POD&cloud=SECURE&count=1&minCudaVersion=12.8")
    rate = check_price(catalog["price"]["secure"])
    overall, regions = capacity(catalog)
    pod.save(OUT / "preflight.json", dict(gpu=GPU, min_cuda="12.8", eligible=len(regions),
             availability=overall, checked_utc=datetime.now(timezone.utc).isoformat(),
             quoted_usd_per_hour=rate, image=pod.IMAGE, max_minutes=MINUTES, total_usd=USD,
             cleanup_s=CLEANUP, reserve_usd=RESERVE, monthly_checks_passed=True,
             max_compute_usd=rate*MINUTES/60, source=os.environ["GITHUB_SHA"]))
    print(f"RTX 5090 | {overall} | eligible regions {len(regions)} | USD {rate}/h | both budget checks passed",
          flush=True)
    return rate, regions


def verify(receipt):
    a = receipt["answer"]
    values = (a["generate_s"], a["load_s"], receipt["prepare_s"], receipt["elapsed_s"])
    if (receipt["lock_sha256"] != hashlib.sha256((HERE / "lock.json").read_bytes()).hexdigest()
            or set(receipt["hashes"]) != AUX | set(LOCK["shards"])
            or not all(re.fullmatch("[0-9a-f]{64}", s) for s in receipt["hashes"].values())
            or any(receipt["hashes"][k] != v for k, v in LOCK["shards"].items())
            or not all(finite(v, .000001) for v in values) or sum(values[:3]) > values[3]
            or a["gpu"] != GPU or a["before"] != [1]*4 or a["after"] != [1]*4
            or a["torch"].split("+")[0] != "2.9.0" or a["cuda"] != "12.8" or a["transformers"] != "4.57.1"
            or type(a["peak_allocated_bytes"]) is not int or type(a["peak_reserved_bytes"]) is not int
            or not 0 < a["peak_allocated_bytes"] <= a["peak_reserved_bytes"] <= 32*1024**3
            or not re.fullmatch("[0-9a-f]{64}", a["rendered_sha256"])
            or type(a["input_tokens"]) is not int or a["input_tokens"] < 1
            or not isinstance(a["output_ids"], list) or not 1 <= len(a["output_ids"]) <= LOCK["max_new_tokens"]
            or any(type(i) is not int or not 0 <= i < 152064 for i in a["output_ids"])
            or len(a["raw"].encode()) > 64000 or a["answer_sha256"] != hashlib.sha256(a["raw"].encode()).hexdigest()):
        raise ValueError("Incomplete generation receipt")
    keep = ("before", "after", "gpu", "torch", "cuda", "transformers", "input_tokens", "rendered_sha256",
            "output_ids", "raw", "answer_sha256", "load_s", "generate_s", "peak_allocated_bytes", "peak_reserved_bytes")
    return dict(answer={k:a[k] for k in keep}, hashes=receipt["hashes"], lock_sha256=receipt["lock_sha256"],
                prepare_s=receipt["prepare_s"], elapsed_s=receipt["elapsed_s"], repairs=0, human_edits=0,
                status="ungraded", source=os.environ["GITHUB_SHA"], image=pod.IMAGE)


def command(sha):
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("Invalid source")
    # Export just the exam files. Never check out the experiment archive or a judge.
    return ("set -eu; umask 022; mkdir /tmp/w2; cd /tmp/w2; git init -q; "
            f"git fetch -q --depth=1 https://github.com/{REPOSITORY}.git {sha}; "
            f'test "$(git rev-parse FETCH_HEAD)" = {sha}; '
            "for f in student.py prompt.txt lock.json worker.py bootstrap.sh; do "
            'git show "FETCH_HEAD:experiments/w2_first_hit/$f" > "$f"; done; '
            'rm -rf /tmp/w2/.git; exec bash bootstrap.sh')


def launch(api, owner, sha, rate, regions):
    token = secrets.token_urlsafe(32)
    body = dict(name=owner, image=pod.IMAGE, cloud="SECURE", disk=45, startSsh=False, ports=["8888/http"],
                gpu=dict(id=GPU, count=1, minCudaVersion="12.8"), dataCenterIds=regions,
                entrypoint=["/bin/bash", "-lc"], cmd=[command(sha)],
                env=dict(BENCH_OWNER=REPOSITORY, BENCH_RUN=owner, RESULT_TOKEN=token, MINIMIND_SHA=sha))
    state = dict(owner=owner, sha=sha, start=time.time(), rate=rate, image=pod.IMAGE)
    marker = PRIVATE / "allocation.json"
    if marker.exists():
        raise RuntimeError("Allocation already attempted")
    pod.save(marker, state)
    deadline = time.monotonic() + WORK
    pod_id = api.call("/pods", "POST", body)["id"]
    if not re.fullmatch("[A-Za-z0-9_-]+", pod_id):
        raise RuntimeError("Invalid allocation identity")
    state["pod_id"] = pod_id
    pod.save(marker, state)
    detail = api.call("/pods/" + pod_id)
    if (detail.get("gpu", {}).get("id") != GPU or detail.get("dataCenterId") not in regions
            or detail.get("name") != owner or detail.get("image") != pod.IMAGE):
        raise RuntimeError("Unexpected allocation")
    state["rate"] = check_price(detail["cost"])
    pod.save(marker, state)
    last = None
    while time.monotonic() + 40 < deadline:
        try:
            response = request(f"https://{pod_id}-8888.proxy.runpod.net/result", token=token, limit=196608)
        except RuntimeError:
            time.sleep(5)
            continue
        if response["commit"] != sha or response["pod"] != pod_id:
            raise RuntimeError("Different worker")
        stage = response["stage"]
        if stage not in ("starting", "smoke", "prepare", "generate"):
            raise RuntimeError("Unexpected phase")
        if stage != last:
            print("W2 phase", stage, flush=True)
            last = stage
        if response["status"] == "complete" and stage == "generate":
            pod.save(OUT / "first.json", verify(response))
            return
        if response["status"] != "running":
            raise RuntimeError("Worker failed during " + stage)
        time.sleep(5)
    raise TimeoutError("Allocation time exhausted")


def cleanup(api, owner):
    if not (PRIVATE / "allocation.json").exists():
        return
    pod.OUT = PRIVATE
    pod.cleanup(api, owner)
    clean = json.loads((PRIVATE / "cleanup.json").read_bytes())
    if clean["absent"] is not True or clean["successive_absent_reads"] < 2:
        raise RuntimeError("Deletion unverified")
    public = {key:clean[key] for key in ("absent", "successive_absent_reads", "allocation_elapsed_s", "estimated_compute_usd")}
    pod.save(OUT / "cleanup.json", public)
    if public["allocation_elapsed_s"] > MINUTES*60 or public["estimated_compute_usd"]+RESERVE > USD:
        raise RuntimeError("Allocation exceeded the approved envelope")
    print("Removal verified by two inventory reads", flush=True)


def main(action):
    owner = "w2-first-hit-" + identity()
    sha = os.environ["GITHUB_SHA"]
    if (os.environ["GITHUB_REF"] != "refs/heads/main" or os.environ["GITHUB_EVENT_NAME"] != "workflow_dispatch"
            or sha != os.environ["W2_EXPECTED_SHA"] or not re.fullmatch("[a-f0-9]{40}", sha)
            or GPU != LOCK["gpu"] or not re.fullmatch(r"ghcr.io/[a-z0-9_./-]+@sha256:[0-9a-f]{64}", pod.IMAGE)):
        raise RuntimeError("Run only the reviewed main revision")
    api = Runpod()
    OUT.mkdir(exist_ok=True)
    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    if action == "cleanup":
        return cleanup(api, owner)
    if action != "run" or os.environ["GITHUB_RUN_ATTEMPT"] != "1":
        raise RuntimeError("Reruns forbidden")
    rate, regions = preflight(api)
    if os.environ["W2_CONFIRM_PAID"] == "true":
        if not regions:
            raise RuntimeError("No eligible secure RTX 5090 placement")
        try:
            launch(api, owner, sha, rate, regions)
        finally:
            cleanup(api, owner)


if __name__ == "__main__":
    main(sys.argv[1])
