"""Reproduce fixed-step and equal-time Qwen3.5-2B comparisons on CPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from zipfile import BadZipFile, ZipFile

from controller import IMAGE, valid_id, verify
from profiles import (BUDGET_SEEDS, CONFIRMATION_SEEDS, DUAL, DUAL_REPLICATION, DUAL_SCOPES,
                      EQUAL_TIME, MATCHED_FIXED, TWO_B_SEEDS)
from weight_archive import MAX_WEIGHT_BYTES, declared_weights

# Identities from the accepted 2b-all artifact (Actions run 45059026463).
DATA_SHA256 = {
    "train": "323e31bde43a9cdb13c898cfb751808a65ac42a1c36a36ba192f4be8a9c09f4b",
    "validation": "64052b2edc54c989a562f622596d34322c48fbb732ee3925e609603bfeec82de",
    "test": "e6fd778078254e6df5ab9cd852a88a5d893f80f44da0b58c94ba638095310d9b",
}
MANIFEST_SHA256 = {
    "validation": "8b4d9d06c0397e321df76891642c2f51f05d161a38f555286e442e407470d25d",
    "test": "04dd9622ffff9ebf60543e0b75b820faeb3c2aa02fedb68cbdea6147c5f9537e",
}
# Original equal-time evidence, Actions run 46126970962.
EQUAL_TIME_SHA256 = "936eda725d88c2f26c0f4dd12f1be1e910959a025b917f82184e00fb2859b097"
MODES = ("adamw", "muon")


def verify_replication(archive, allocation, cleanup, worker, weights_path):
    """Tie the downloaded weights and the removal receipt to this fresh batch."""
    reads = cleanup.get("successive_absent_reads")
    if (not valid_id(allocation["pod_id"]) or cleanup.get("pod_id") != allocation["pod_id"]
            or not allocation["owner"] or cleanup.get("name") != allocation["owner"]
            or type(reads) is not int or reads < 2):
        raise ValueError("Missing or mismatched Pod cleanup evidence")
    if weights_path is None or len(archive.namelist()) != len(set(archive.namelist())):
        raise ValueError("Expected unambiguous evidence and a separate weight archive")
    expected = declared_weights(worker["files"], DUAL_REPLICATION)
    receipt = json.loads(archive.read("weight-downloads.json"))
    if not expected or receipt != {"scope": DUAL_REPLICATION, "sha256": expected}:
        raise ValueError("Weight receipt disagrees with the training records")
    # Read members directly. The controller already verified the set of steps
    # for each arm, including a missed target or a crossing exactly at step 200.
    with ZipFile(weights_path) as weights:
        if sorted(weights.namelist()) != sorted(expected):
            raise ValueError("Missing, extra or duplicate endpoint weight files")
        for name, digest in expected.items():
            if not 0 < weights.getinfo(name).file_size <= MAX_WEIGHT_BYTES:
                raise ValueError(f"Invalid endpoint weight size: {name}")
            with weights.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Endpoint weight checksum mismatch: {name}")


def read_batch(path, expected_scopes, *, matched_signatures=None, weights_path=None):
    with ZipFile(path) as archive:
        allocation = json.loads(archive.read("allocation.json"))
        worker = json.loads(archive.read("worker.json"))
        cleanup = json.loads(archive.read("cleanup.json"))
        scope = allocation["scope"]
        if scope not in expected_scopes:
            raise ValueError(f"{path}: unexpected or duplicate scope {scope}")
        if worker["status"] != "passed" or cleanup["absent"] is not True:
            raise ValueError(f"{path}: incomplete run or cleanup")
        if allocation["gpu"] != "NVIDIA GeForce RTX 4090" or allocation["image"] != IMAGE:
            raise ValueError(f"{path}: unexpected GPU or image")
        verify(worker, allocation["sha"], allocation["pod_id"], scope)
        if scope == DUAL_REPLICATION:
            verify_replication(archive, allocation, cleanup, worker, weights_path)
    files = worker["files"]

    def read(name):
        return json.loads(files["performance/" + name]["text"])

    if read("resolved-config.json")["data_sha256"] != DATA_SHA256:
        raise ValueError(f"{path}: dataset differs from the 2B baseline")
    for split, digest in MANIFEST_SHA256.items():
        if files[f"performance/{split}-examples.json"]["sha256"] != digest:
            raise ValueError(f"{path}: {split} row identities differ from the baseline")

    expected_order = [(seed, mode) for seed in TWO_B_SEEDS[scope]
                      for mode in (reversed(MODES) if seed % 2 else MODES)]
    actual_order = [(r["seed"], r["mode"]) for r in read("summary.json")["runs"]]
    if actual_order != expected_order:
        raise ValueError(f"{path}: missing, duplicate or out-of-order performance arm")

    pairs = []
    for seed in TWO_B_SEEDS[scope]:
        pair = {"seed": seed}
        for mode in MODES:
            row = read(f"{mode}-{seed}/result.json")
            env = row["environment"]
            if env["git_commit"] != allocation["sha"] or env["gpu"] != allocation["gpu"]:
                raise ValueError(f"{mode}-{seed}: training provenance mismatch")
            if matched_signatures is not None:
                if env["git_dirty"] is not False:
                    raise ValueError("Matched-budget training requires a clean checkout")
                # Only the stopping policy and local cache bookkeeping may differ.
                recipe = {k: v for k, v in row["config"].items()
                          if k not in ("step_budget_seconds", "data_root", "data_fingerprints")}
                stack = [env["python"], env["cuda_runtime"], env["versions"]]
                matched_signatures.add(json.dumps([recipe, stack], sort_keys=True))
            timing = row["timing"]["mean_ms"]
            peak = row["peak_cuda"]["train"]["allocated_mib"]
            if not all(math.isfinite(v) and v > 0 for v in (timing, peak)):
                raise ValueError(f"{mode}-{seed}: invalid timing or peak memory")
            pair[mode] = {
                "validation_f1": row["validation"]["eval_f1"],
                "test_f1": row["test"]["eval_f1"],
                "test_accuracy": row["test"]["eval_accuracy"],
                "step_ms": timing,
                "train_peak_gib": peak / 1024,
            }
            if scope in (MATCHED_FIXED, *DUAL_SCOPES):
                pair[mode].update(global_steps=row["global_steps"],
                                  step_seconds=math.fsum(s["ms"] for s in row["step_time_ms"]) / 1000,
                                  train_wall_seconds=row["train_wall_seconds"])
            if scope in DUAL_SCOPES:
                timed = row["timed_snapshot"]
                pair[mode]["timed_step"] = timed["step"]
                pair[mode]["timed_seconds"] = timed["elapsed_seconds"]
                if timed["step"] is not None:
                    pair[mode]["timed_validation_f1"] = timed["validation"]["eval_f1"]
            if scope == EQUAL_TIME:
                budget = row["step_budget"]
                pair[mode].update(global_steps=row["global_steps"], step_seconds=budget["elapsed_seconds"],
                                  train_wall_seconds=row["train_wall_seconds"])
                if budget["outcome"] != "reached":
                    pair.setdefault("below_target", []).append(mode)
        if "below_target" not in pair:
            pair["validation_delta_pp"] = 100 * (pair["muon"]["validation_f1"] - pair["adamw"]["validation_f1"])
        pairs.append(pair)
    return scope, allocation["sha"], pairs


def matched_budgets(paths):
    """Compare validation gaps at two budgets on the same four training seeds."""
    if len(paths) != 2:
        raise ValueError("Expected original equal-time ZIP followed by matched 200-step ZIP")
    timed_path, fixed_path = map(Path, paths)
    if hashlib.sha256(timed_path.read_bytes()).hexdigest() != EQUAL_TIME_SHA256:
        raise ValueError("First archive must be the original equal-time ZIP from run 46126970962")
    signatures = set()
    _, timed_commit, timed_pairs = read_batch(timed_path, {EQUAL_TIME}, matched_signatures=signatures)
    _, fixed_commit, fixed_pairs = read_batch(fixed_path, {MATCHED_FIXED}, matched_signatures=signatures)
    if len(signatures) != 1:
        raise ValueError("Matched-budget training recipes or runtime versions differ")
    if any(tuple(p["seed"] for p in batch) != BUDGET_SEEDS for batch in (timed_pairs, fixed_pairs)):
        raise ValueError("Expected every matched seed in both budgets")

    pairs = []
    for timed, fixed in zip(timed_pairs, fixed_pairs):
        if "below_target" in timed:
            raise ValueError("Missing equal-time target")
        change = fixed["validation_delta_pp"] - timed["validation_delta_pp"]
        pairs.append({"seed": fixed["seed"], "equal_time": timed, "fixed_steps": fixed,
                      "validation_gap_change_pp": change})
    changes = [p["validation_gap_change_pp"] for p in pairs]
    leave_one_out = [mean(v for j, v in enumerate(changes) if j != i) for i in range(len(changes))]
    return {"cohort": "matched-budgets", "equal_time_commit": timed_commit, "fixed_steps_commit": fixed_commit,
            "equal_time_archive_sha256": EQUAL_TIME_SHA256,
            "fixed_steps_archive_sha256": hashlib.sha256(fixed_path.read_bytes()).hexdigest(),
            "pairs": pairs, "mean_equal_time_gap_pp": mean(p["validation_delta_pp"] for p in timed_pairs),
            "mean_fixed_steps_gap_pp": mean(p["validation_delta_pp"] for p in fixed_pairs),
            "mean_validation_gap_change_pp": mean(changes),
            "leave_one_seed_out_gap_change_range_pp": [min(leave_one_out), max(leave_one_out)]}


def report(cohort, paths):
    if cohort in ("dual-endpoints", "dual-replication"):
        replication = cohort == "dual-replication"
        if replication and len(paths) != 2:
            raise ValueError("Expected seeds 59–62 evidence ZIP followed by endpoint weights ZIP")
        if not replication and len(paths) != 1:
            raise ValueError("Expected one dual-endpoint evidence archive")
        signatures = set()
        scope = DUAL_REPLICATION if replication else DUAL
        _, commit, pairs = read_batch(paths[0], {scope}, matched_signatures=signatures,
                                      weights_path=paths[1] if replication else None)
        if len(signatures) != 1:
            raise ValueError("Dual-endpoint training recipes or runtimes differ")
        gaps = []
        for pair in pairs:
            if all("timed_validation_f1" in pair[m] for m in MODES):
                gap = 100 * (pair["muon"]["timed_validation_f1"] - pair["adamw"]["timed_validation_f1"])
                pair["timed_gap_pp"] = gap
                gaps.append(gap)
        fixed = [p["validation_delta_pp"] for p in pairs]
        result = {"cohort": cohort, "commit": commit, "pairs": pairs, "fixed_mean_gap_pp": mean(fixed),
                  "timed_complete_pairs": len(gaps), "timed_status": "incomplete"}
        if replication:
            result["fixed_muon_wins"] = sum(g > 0 for g in fixed)
            for key, path in zip(("evidence_sha256", "weights_sha256"), paths):
                with Path(path).open("rb") as stream:
                    result[key] = hashlib.file_digest(stream, "sha256").hexdigest()
        if len(gaps) == len(pairs):
            loo = [mean(gaps[:i] + gaps[i+1:]) for i in range(len(gaps))]
            result.update(timed_status="complete", timed_mean_gap_pp=mean(gaps),
                          timed_muon_wins=sum(g > 0 for g in gaps),
                          timed_leave_one_out_range_pp=[min(loo), max(loo)],
                          timed_quality_first_muon=mean(gaps) > 0 and min(loo) > 0)
        return result
    if cohort == "matched-budgets":
        return matched_budgets(paths)
    scopes = {"baseline": {"2b-all"}, "confirmation": set(CONFIRMATION_SEEDS), "equal-time": {EQUAL_TIME}}
    remaining = scopes[cohort]
    commits = set()
    pairs = []
    for path in paths:
        scope, commit, batch = read_batch(path, remaining)
        remaining.remove(scope)
        commits.add(commit)
        pairs.extend(batch)
    if remaining:
        raise ValueError(f"Missing scopes: {sorted(remaining)}")
    if len(commits) != 1:
        raise ValueError("Batches used different training commits")
    pairs.sort(key=lambda pair: pair["seed"])
    result = {"cohort": cohort, "commit": commits.pop(), "pairs": pairs}
    if cohort == "equal-time":
        complete = all("below_target" not in pair for pair in pairs)
        result.update(target_seconds=180, comparison_status="complete" if complete else "incomplete")
        if not complete:
            return result
    deltas = [p["validation_delta_pp"] for p in pairs]
    leave_one_out = [mean(d for j, d in enumerate(deltas) if j != i) for i in range(len(deltas))]
    averages = {mode: {k: mean(p[mode][k] for p in pairs) for k in pairs[0][mode]} for mode in MODES}
    if cohort == "equal-time":
        result["quality_first_muon"] = mean(deltas) > 0 and min(leave_one_out) > 0
    return {
        **result, "means": averages,
        "validation_delta_pp": mean(deltas),
        "muon_wins": sum(d > 0 for d in deltas), "ties": deltas.count(0),
        "adamw_wins": sum(d < 0 for d in deltas),
        "leave_one_seed_out_range_pp": [min(leave_one_out), max(leave_one_out)],
        "muon_step_overhead_pct": 100 * (averages["muon"]["step_ms"] / averages["adamw"]["step_ms"] - 1),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=["baseline", "confirmation", "equal-time", "matched-budgets",
                                          "dual-endpoints", "dual-replication"])
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        print(json.dumps(report(args.cohort, args.archives), indent=2, allow_nan=False))
    except (OSError, BadZipFile, KeyError, ValueError) as error:
        parser.exit(1, f"Invalid benchmark evidence: {error}\n")
