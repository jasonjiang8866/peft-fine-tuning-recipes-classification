"""Reconstruct paired outcomes from complete, checksummed validation traces."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "configs/protocol.json").read_text())
ARMS = ("adamw", "muon")


def read_run(path):
    meta = json.loads((path / "run.json").read_text())
    raw = (path / "eval.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["eval_sha256"]:
        raise ValueError("Validation trace checksum mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    expected = list(range(0, meta["updates"] + 1, meta["eval_every"]))
    if [r["step"] for r in rows] != expected or expected[-1] != meta["updates"]:
        raise ValueError("Missing scheduled validation")
    prev = None
    for r in rows:
        if (not all(math.isfinite(r[k]) and r[k] >= 0 for k in ("train_s", "wall_s", "val_loss"))
                or r["wall_s"] < r["train_s"] or r["val_tokens"] < 1
                or r["val_tokens"] != rows[0]["val_tokens"]):
            raise ValueError("Invalid validation measurement")
        if prev and any(r[k] <= prev[k] for k in ("train_s", "wall_s", "train_tokens")):
            raise ValueError("Non-increasing times or token counts")
        prev = r
    if (any(rows[0][k] != 0 for k in ("train_s", "wall_s", "train_tokens"))
            or rows[-1]["train_tokens"] != meta["valid_training_tokens"]):
        raise ValueError("Invalid trace endpoint")
    return meta, rows


def check_pair(a, m):
    left, lr = a
    right, rr = m
    shared = ("phase", "seed", "updates", "eval_every", "batch", "microbatch", "sequence_length",
              "device", "dtype", "sdpa", "gpu", "git_sha", "code_hashes", "versions", "manifest_sha256",
              "protocol_sha256", "model_revision", "initial_sha256", "order_sha256",
              "data_kind", "split", "val_documents", "parameters")
    if left["arm"] != "adamw" or right["arm"] != "muon" or any(left[k] != right[k] for k in shared):
        raise ValueError("Incompatible paired runs")
    if not math.isclose(lr[0]["val_loss"], rr[0]["val_loss"], rel_tol=0, abs_tol=1e-6):
        raise ValueError("Step-zero loss mismatch")
    if any((x["step"], x["train_tokens"], x["val_tokens"]) != (y["step"], y["train_tokens"], y["val_tokens"])
           for x, y in zip(lr, rr, strict=True)):
        raise ValueError("Paired data or evaluation cadence mismatch")


def paired_summary(a, m):
    check_pair(a, m)
    arms = {}
    for name, (meta, trace) in zip(ARMS, (a, m), strict=True):
        arms[name] = dict(initial_loss=trace[0]["val_loss"], last_loss=trace[-1]["val_loss"], updates=meta["updates"],
                          target_tokens=trace[-1]["train_tokens"], train_s=trace[-1]["train_s"],
                          end_to_end_s=trace[-1]["wall_s"], ms_per_update=trace[-1]["train_s"] * 1000 / meta["updates"],
                          peak_vram_bytes=meta["peak_vram_bytes"])
    return dict(phase=a[0]["phase"], seed=a[0]["seed"], arms=arms)


def crossing(rows, target):
    previous = rows[0]
    for r in rows:
        if r["val_loss"] <= target:
            return dict(status="reached", seconds=r["train_s"], previous_s=previous["train_s"],
                        wall_s=r["wall_s"], update=r["step"], tokens=r["train_tokens"])
        previous = r
    return dict(status="right_censored", last_s=rows[-1]["train_s"], last_update=rows[-1]["step"])


def loss_at_time(rows, seconds):
    for r in rows:
        if seconds == r["train_s"]:
            return {"loss": r["val_loss"], "gap_s": 0.0}
    for left, right in zip(rows, rows[1:]):
        if left["train_s"] < seconds < right["train_s"]:
            width = right["train_s"] - left["train_s"]
            w = (seconds - left["train_s"]) / width
            return {"loss": left["val_loss"] + w * (right["val_loss"] - left["val_loss"]), "gap_s": width}
    return None


def screen_name(arm, rate):
    return f"{arm}-{rate:g}"


def freeze(root):
    rates, evidence = {}, {}
    baseline = None
    for arm in ARMS:
        candidates = []
        for rate in P[arm + "_rates"]:
            key = screen_name(arm, rate)
            meta, rows = read_run(root / "screen" / key)
            if (meta["phase"], meta["arm"], meta["seed"], meta["matrix_lr"], meta["updates"], meta["split"]) != (
                    "screen", arm, P["screen_seed"], rate, P["screen_updates"], "tune"):
                raise ValueError("Unexpected LR screen")
            identity = [meta[k] for k in ("device", "gpu", "data_kind", "manifest_sha256", "protocol_sha256",
                                          "initial_sha256", "order_sha256", "versions", "code_hashes", "git_sha")]
            if meta["device"] != "cuda" or meta["data_kind"] != "official" or (baseline is not None and identity != baseline):
                raise ValueError("LR trials must use the same official corpus, GPU, build and initial state")
            baseline = identity
            candidates.append((rows[-1]["val_loss"], rate))
            evidence[key] = meta["eval_sha256"]
        rates[arm] = min(candidates)[1]
    return rates, evidence


def reference_lock(root, rates, screen_hashes):
    meta, rows = read_run(root / "reference")
    screen, _ = read_run(root / "screen" / screen_name("adamw", rates["adamw"]))
    if any(meta[k] != screen[k] for k in ("gpu", "git_sha", "code_hashes", "versions", "manifest_sha256", "protocol_sha256")):
        raise ValueError("Reference environment differs from LR screen")
    if (meta["phase"], meta["arm"], meta["seed"], meta["matrix_lr"], meta["updates"], meta["split"]) != (
            "reference", "adamw", P["reference_seed"], rates["adamw"], P["max_updates"], "eval"):
        raise ValueError("Unexpected reference run")
    by_step = {row["step"]: row for row in rows}
    return dict(rates=rates, screen_hashes=screen_hashes, reference_sha256=meta["eval_sha256"],
                protocol_sha256=meta["protocol_sha256"], manifest_sha256=meta["manifest_sha256"],
                targets={str(s): by_step[s]["val_loss"] for s in P["calibration_updates"]},
                common_seconds=by_step[P["primary_update"]]["train_s"])


def summarize(root):
    frozen = json.loads((root / "frozen.json").read_text())
    if frozen != reference_lock(root, *freeze(root)):
        raise ValueError("Frozen targets or learning rates disagree with pilot evidence")
    reference, _ = read_run(root / "reference")
    target = frozen["targets"][str(P["primary_update"])]
    curves, pairs = [], []
    for seed in P["confirmation_seeds"]:
        arms = [read_run(root / "confirm" / f"{name}-{seed}") for name in ARMS]
        check_pair(*arms)
        row = {"seed": seed}
        for name, (meta, trace) in zip(ARMS, arms, strict=True):
            if ((meta["phase"], meta["seed"], meta["matrix_lr"], meta["updates"], meta["device"], meta["data_kind"])
                    != ("confirm", seed, frozen["rates"][name], P["max_updates"], "cuda", "official")
                    or any(meta[k] != reference[k] for k in ("git_sha", "gpu", "versions", "code_hashes", "manifest_sha256",
                                                            "protocol_sha256", "dtype", "sdpa"))):
                raise ValueError("Confirmation does not match the frozen experiment")
            curves.append((seed, name, trace))
            hit = crossing(trace, target)
            timed = loss_at_time(trace, frozen["common_seconds"])
            row[name] = dict(primary=hit, sensitivity={s: crossing(trace, loss) for s, loss in frozen["targets"].items()},
                             common_time=timed, ms_per_update=1000 * trace[-1]["train_s"] / meta["updates"],
                             peak_vram_bytes=meta["peak_vram_bytes"])
        a, m = (row[name]["primary"] for name in ARMS)
        reached = all(h["status"] == "reached" for h in (a, m)) and a["seconds"] > 0
        row["saving_pct"] = 100 * (1 - m["seconds"] / a["seconds"]) if reached else None
        row["seconds_saved"] = a["seconds"] - m["seconds"] if reached else None
        row["resolved"] = reached and (m["seconds"] < a["previous_s"] or a["seconds"] < m["previous_s"])
        pairs.append(row)
    values = [p["saving_pct"] for p in pairs]
    effect = median(values) if None not in values else None
    matched = [p["muon"]["common_time"]["loss"] - p["adamw"]["common_time"]["loss"]
               for p in pairs if all(p[a]["common_time"] is not None for a in ARMS)]
    delta = median(matched) if len(matched) == len(pairs) else None
    decision = "incomplete" if effect is None or delta is None else "extend_or_refine"
    if effect is not None and delta is not None and all(p["resolved"] for p in pairs):
        if min(values) > 0 and effect >= P["minimum_saving_pct"] and delta <= 0:
            decision = "scale_up"
        elif (min(values) >= 0 or max(values) <= 0) and effect <= 5:
            decision = "stop_at_64m"
    return dict(primary_loss=target, pairs=pairs, median_saving_pct=effect, median_common_time_ce_delta=delta,
                decision=decision), curves


def report(root):
    result, curves = summarize(root)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(len(P["confirmation_seeds"]), 1, sharex=True, figsize=(8, 8))
    for seed, name, rows in curves:
        ax = axes[P["confirmation_seeds"].index(seed)]
        ax.plot([r["train_s"] for r in rows], [r["val_loss"] for r in rows], label=name)
        ax.set_ylabel(f"Seed {seed}\nCE (nats/token)")
    for ax in axes:
        ax.axhline(result["primary_loss"], color="gray", linestyle="--", label="Target")
        ax.legend()
    axes[-1].set_xlabel("Training wall time (s)")
    fig.tight_layout()
    fig.savefig(root / "validation-loss.png", dpi=160)
    plt.close(fig)
    with (root / "paired.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["seed", "arm", "status", "training_s", "previous_s", "end_to_end_s", "update",
                         "target_tokens", "censored_at_s", "pair_saving_pct", "mean_ms_per_update", "peak_vram_bytes"])
        for p in result["pairs"]:
            for arm in ARMS:
                h = p[arm]["primary"]
                writer.writerow([p["seed"], arm, h["status"], h.get("seconds"), h.get("previous_s"), h.get("wall_s"),
                                 h.get("update"), h.get("tokens"), h.get("last_s"), p["saving_pct"],
                                 p[arm]["ms_per_update"], p[arm]["peak_vram_bytes"]])
    (root / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result["decision"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    print(report(parser.parse_args().study))
