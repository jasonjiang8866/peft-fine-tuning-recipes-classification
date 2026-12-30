"""One attached GPU, two MiniMind depths. Planning and replay require only the standard library."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

from protocol import HERE, P, STUDIES, check_parameters, fingerprint
from report import ARMS, check_pair, check_protocol, crossing, read_run


LOCK = HERE / "configs/cross_scale.json"
LOCK_SHA = "47a526d0943042ce92e5a5694a342d9c40f911f4cc3eec59a33c6b794ad192ec"
SCALES = {"64M": "extended", "115M": "dense115m"}
ARMS_BY_ID = {"A": ("64M", "adamw"), "B": ("64M", "muon"),
              "C": ("115M", "adamw"), "D": ("115M", "muon")}
UPDATES = {"cpu": 2, "pilot": 60, "confirm": 1600}
DEVICES = {"NVIDIA GeForce RTX 4090": [8, 9], "NVIDIA GeForce RTX 5090": [12, 0]}
SOURCES = ("train.py", "prepare_data.py", "report.py", "run.py", "protocol.py", "cross_scale.py",
           "configs/protocol.json", "configs/splits.json", "configs/extended.json", "configs/cross_scale.json")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes(scale):
    names = SOURCES + (("configs/dense115m.json",) if scale == "115M" else ())
    return {name: digest(HERE / name) for name in names}


def validate_blocks(blocks):
    seeds = [seed for seed, _, _ in blocks]
    used = {n for cfg in STUDIES.values()
            for n in (cfg["screen_seed"], cfg["reference_seed"], *cfg["confirmation_seeds"])}
    if (len(blocks) != 4 or any(type(s) is not int or s < 0 for s in seeds)
            or len(set(seeds)) != 4 or used.intersection(seeds)):
        raise ValueError("Four distinct, unused confirmation seeds required")
    orders = [order for _, order, _ in blocks]
    if any(sorted(row) != list("ABCD") for row in orders + list(zip(*orders, strict=True))):
        raise ValueError("Missing arm or unbalanced slot")
    transitions = Counter((a, b) for row in orders for a, b in zip(row, row[1:]))
    if len(transitions) != 12 or max(transitions.values()) != 1:
        raise ValueError("Unbalanced adjacent conditions")


def plan(stage):
    if stage not in UPDATES or digest(LOCK) != LOCK_SHA:
        raise ValueError("Unknown stage or modified cross-scale lock")
    cfg = json.loads(LOCK.read_text())
    validate_blocks(cfg["blocks"])
    if any(fingerprint(STUDIES[key]) != cfg["protocols"][scale] for scale, key in SCALES.items()):
        raise ValueError("Historical training recipe changed")
    cpu = stage == "cpu"
    kind = "fixture" if cpu else "official"
    blocks = cfg["blocks"] if stage == "confirm" else [cfg[stage]]
    cells = []
    for seed, order, order_sha in blocks:
        for letter in order:
            scale, arm = ARMS_BY_ID[letter]
            slot = len(cells)
            cells.append(dict(slot=slot, scale=scale, arm=arm, seed=seed, matrix_lr=cfg["matrix_lr"][arm],
                              order_sha256=order_sha, path=f"{slot:02d}-{seed}-{scale}-{arm}"))
    return dict(study=cfg["study"], stage=stage, lock_sha256=LOCK_SHA, data_kind=kind,
                manifest_sha256=cfg["manifest_sha256"][kind], updates=UPDATES[stage],
                batch=4 if cpu else P["effective_batch"], microbatch=2 if cpu else P["microbatch"],
                sequence_length=32 if cpu else P["sequence_length"], eval_every=1 if cpu else P["eval_every"],
                target_ce=cfg["target_ce"] if stage == "confirm" else None,
                minimum_median_pct=cfg["minimum_median_pct"] if stage == "confirm" else None, cells=cells)


def training_profile(args, config):
    spec = plan(args.phase.removeprefix("scale-"))
    if type(args.scale_slot) is not int or not 0 <= args.scale_slot < len(spec["cells"]):
        raise ValueError("Missing or invalid cross-scale slot")
    cell = spec["cells"][args.scale_slot]
    if (args.arm != cell["arm"] or args.seed != cell["seed"] or args.protocol != SCALES[cell["scale"]]
            or config != STUDIES[args.protocol] or args.layout is not None or args.matrix_lr is not None
            or args.profile_next):
        raise ValueError("Unexpected cross-scale worker arguments")
    return cell["matrix_lr"], spec["updates"]


def check_device(hw):
    if (not hw or hw["name"] not in DEVICES or hw["capability"] != DEVICES[hw["name"]]
            or not isinstance(hw["uuid"], str) or not hw["uuid"].strip() or not hw["driver"]
            or type(hw["memory_bytes"]) is not int or hw["memory_bytes"] <= 0):
        raise ValueError("Expected a single physical RTX 4090 or RTX 5090")


def check_inputs(stage, slot, manifest_sha, order_sha, hw):
    """Stop the worker before initialization if the inputs or device are wrong."""
    spec = plan(stage)
    if manifest_sha != spec["manifest_sha256"] or order_sha != spec["cells"][slot]["order_sha256"]:
        raise ValueError("Unexpected manifest or permutation before training")
    if stage != "cpu":
        check_device(hw)


def check_identity(meta, spec, cell):
    cpu = spec["stage"] == "cpu"
    config = STUDIES[SCALES[cell["scale"]]]
    expected = {k: spec[k] for k in ("updates", "batch", "microbatch", "sequence_length", "eval_every",
                                     "data_kind", "manifest_sha256")}
    expected.update({k: cell[k] for k in ("seed", "arm", "matrix_lr", "order_sha256")})
    expected.update(phase="scale-" + spec["stage"], scale_slot=cell["slot"], split="eval",
                    protocol_sha256=fingerprint(config), model_revision=P["model_revision"],
                    val_documents=5 if cpu else P["heldout_documents"], code_hashes=source_hashes(cell["scale"]),
                    input_positions=spec["updates"] * spec["batch"] * spec["sequence_length"])
    if (any(type(meta[k]) is not type(v) or meta[k] != v for k, v in expected.items())
            or any(k in meta for k in ("layout", "timeline_sha256", "smoke_ms"))
            or not re.fullmatch("[0-9a-f]{40}", meta["git_sha"])
            or not all(re.fullmatch("[0-9a-f]{64}", meta[k]) for k in ("initial_sha256", "final_sha256"))
            or meta["initial_sha256"] == meta["final_sha256"]):
        raise ValueError("Wrong slot, seed, workload, source, weights or recipe")
    versions = meta["versions"]
    if (versions["torch"].split("+")[0] != "2.9.0" or versions["transformers"] != "5.10.1"
            or versions["numpy"] != "2.2.6"):
        raise ValueError("Unpinned runtime")
    matrix, aux = meta["optimizer_settings"]
    if (matrix["lr"] != cell["matrix_lr"] or aux["lr"] != config["aux_lr"]
            or any(g["weight_decay"] != config["weight_decay"] for g in (matrix, aux))
            or not aux.get("decoupled_weight_decay")
            or (cell["arm"] == "adamw" and not matrix.get("decoupled_weight_decay"))
            or (cell["arm"] == "muon" and (matrix["ns_steps"], matrix["momentum"], matrix["nesterov"],
                                          matrix["adjust_lr_fn"]) != (5, .95, True, None))):
        raise ValueError("Wrong optimizer settings")
    hw, peak = meta["gpu"], meta["peak_vram_bytes"]
    if cpu:
        check_parameters(meta["parameters"], config)
        if (meta["device"], meta["dtype"], meta["sdpa"], hw, peak) != ("cpu", "fp32", "MATH", None, None):
            raise ValueError("CPU fixture cannot claim CUDA work")
    else:
        check_protocol(meta, config, "eval")
        check_device(hw)
        if not versions["cuda"] or type(peak) is not int or not 0 < peak <= hw["memory_bytes"]:
            raise ValueError("Invalid CUDA runtime or memory measurement")


def read_cell(root, spec, cell):
    meta, rows = read_run(root / cell["path"])
    check_identity(meta, spec, cell)
    if spec["target_ce"] is not None and rows[0]["val_loss"] <= spec["target_ce"]:
        raise ValueError("Initial loss already at target")
    for i, row in enumerate(rows):
        if (any(type(row[k]) is not int for k in ("step", "train_tokens", "val_tokens"))
                or any(type(row[k]) not in (int, float) for k in ("train_s", "wall_s", "val_loss"))
                or row["val_loss"] <= 0 or (spec["stage"] != "cpu" and row["val_tokens"] != 117394)):
            raise ValueError("Invalid validation point")
        if i:
            prev = rows[i - 1]
            docs = spec["eval_every"] * spec["batch"]
            if (not docs <= row["train_tokens"] - prev["train_tokens"] <= docs * (spec["sequence_length"] - 1)
                    or row["wall_s"] - prev["wall_s"] + 1e-6 < row["train_s"] - prev["train_s"]):
                raise ValueError("Impossible training interval")
    return meta, rows


def measurements(run, spec):
    meta, rows = run
    item = dict(initial_ce=rows[0]["val_loss"], final_ce=rows[-1]["val_loss"],
                valid_targets=rows[-1]["train_tokens"])
    if spec["stage"] == "cpu":
        return item
    # The 40-step LR warmup is outside the fixed diagnostic window.
    end = min(400, spec["updates"])
    steady = [1000 * (b["train_s"] - a["train_s"]) / spec["eval_every"]
              for a, b in zip(rows, rows[1:]) if 40 <= a["step"] < b["step"] <= end]
    item.update(peak_bytes=meta["peak_vram_bytes"], steady_ms=median(steady))
    if spec["stage"] == "pilot":
        # One validation interval after warmup. Excludes process setup and initial eval.
        item["last_interval_wall_s"] = rows[-1]["wall_s"] - rows[-2]["wall_s"]
    else:
        item["first_hit"] = crossing(rows, spec["target_ce"])
    return item


def compare(pair):
    a, m = (pair[arm]["first_hit"] for arm in ARMS)
    if any(hit["status"] != "reached" for hit in (a, m)):
        return None
    return dict(training_saving_pct=100 * (1 - m["seconds"] / a["seconds"]),
                wall_saving_pct=100 * (1 - m["wall_s"] / a["wall_s"]),
                update_saving_pct=100 * (1 - m["update"] / a["update"]),
                step_cost_change_pct=100 * ((m["seconds"] / m["update"]) / (a["seconds"] / a["update"]) - 1),
                resolved_win=m["seconds"] < a["previous_s"])


def summarize(root, stage):
    spec = plan(stage)
    expected = {cell["path"] + "/" + f for cell in spec["cells"] for f in ("run.json", "eval.jsonl")}
    expected.update(("manifest.json", "plan.json"))
    paths = list(root.rglob("*"))
    actual = {p.relative_to(root).as_posix() for p in paths if not p.is_dir()}
    if any(p.is_symlink() for p in paths) or actual - {"summary.json"} != expected:
        raise ValueError("Unexpected or missing study files")
    if ((root / "plan.json").read_text() != encode(spec)
            or digest(root / "manifest.json") != spec["manifest_sha256"]):
        raise ValueError("Study plan or cache manifest differs")
    reference, initial = None, set()
    groups, token_series = {}, {}
    for cell in spec["cells"]:
        meta, rows = read_cell(root, spec, cell)
        identity = (meta["git_sha"], meta["versions"], meta["gpu"])
        if reference is not None and reference != identity:
            raise ValueError("Changed commit, runtime or physical GPU")
        reference = identity
        tokens = [(r["train_tokens"], r["val_tokens"]) for r in rows]
        if token_series.setdefault(cell["seed"], tokens) != tokens:
            raise ValueError("Token counts differ across optimizer or scale")
        key = cell["seed"], cell["scale"]
        groups.setdefault(key, {})[cell["arm"]] = (meta, rows)

    pairs = []
    for (seed, scale), runs in groups.items():
        check_pair(runs["adamw"], runs["muon"])
        weights = runs["adamw"][0]["initial_sha256"]
        if weights in initial:
            raise ValueError("Repeated initialization across pairs")
        initial.add(weights)
        pair = {arm: measurements(runs[arm], spec) for arm in ARMS}
        pairs.append(dict(seed=seed, scale=scale, **pair,
                          comparison=compare(pair) if stage == "confirm" else None))

    result = dict(stage=stage, status="unscored", target_ce=spec["target_ce"], pairs=pairs,
                  medians=None, qualifies_for_larger_scale=False,
                  files={path: digest(root / path) for path in sorted(expected)})
    if stage == "pilot":
        intervals = UPDATES["confirm"] // spec["eval_every"]
        result["projected_16_curve_wall_s_excluding_setup"] = 4 * intervals * math.fsum(
            pair[arm]["last_interval_wall_s"] for pair in pairs for arm in ARMS)
    if stage == "confirm":
        if len(pairs) != 8 or any(p["comparison"] is None for p in pairs):
            result["status"] = "incomplete"
            return result
        medians = {}
        for scale in SCALES:
            comps = [p["comparison"] for p in pairs if p["scale"] == scale]
            medians[scale] = {k: median(c[k] for c in comps) for k in comps[0] if k != "resolved_win"}
        qualifies = (all(p["comparison"]["resolved_win"] for p in pairs)
                     and all(m["training_saving_pct"] >= spec["minimum_median_pct"] for m in medians.values()))
        result.update(status="complete", medians=medians, qualifies_for_larger_scale=qualifies)
    return result


def verify(root, stage):
    replay = summarize(root, stage)
    if (root / "summary.json").read_text() != encode(replay):
        raise ValueError("Summary does not reproduce")
    return replay


def encode(data):
    return json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"


def run(stage, cache, out):
    spec = plan(stage)
    manifest = cache / "manifest.json"
    if digest(manifest) != spec["manifest_sha256"]:
        raise ValueError("Wrong input cache for this stage")
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(encode(spec))
    (out / "manifest.json").write_bytes(manifest.read_bytes())
    baseline = None
    for cell in spec["cells"]:
        print(f"Starting {cell['path']}", file=sys.stderr, flush=True)
        subprocess.run([sys.executable, str(HERE / "train.py"), "--phase", "scale-" + stage,
                        "--scale-slot", str(cell["slot"]), "--protocol", SCALES[cell["scale"]],
                        "--arm", cell["arm"], "--seed", str(cell["seed"]), "--cache", str(cache),
                        "--output", str(out / cell["path"])], stdout=sys.stderr, check=True)
        meta, _ = read_cell(out, spec, cell)
        identity = (meta["git_sha"], meta["versions"], meta["gpu"])
        if baseline is not None and identity != baseline:
            raise ValueError("Changed commit, runtime or physical GPU")
        baseline = identity
    result = summarize(out, stage)
    (out / "summary.json").write_text(encode(result))
    return verify(out, stage)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="action", required=True)
    for action in ("plan", "run", "verify"):
        sub = modes.add_parser(action)
        sub.add_argument("--stage", choices=UPDATES, required=True)
        if action == "run":
            sub.add_argument("--cache", required=True, type=Path)
        if action != "plan":
            sub.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    if args.action == "plan":
        result = plan(args.stage)
    elif args.action == "run":
        result = run(args.stage, args.cache, args.output)
    else:
        result = verify(args.output, args.stage)
    print(encode(result), end="")


if __name__ == "__main__":
    main()
