"""Execute a paired check, a 20-update GPU smoke, or the preregistered study on an existing GPU."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import graph_race
import speedrun
import speedrun_graph
from protocol import CPU_STAGES, GPU_STAGES, HERE, STUDIES
from report import ARMS, check_protocol, freeze, paired_summary, read_run, reference_lock, report, screen_name


def run_stage(stage, cache, out):
    if stage in graph_race.STAGES:
        return graph_race.run_stage(stage, cache, out)
    if stage in speedrun_graph.PLANS:
        return speedrun_graph.run_stage(stage, cache, out)
    if stage in speedrun.STAGES:
        return speedrun.run_stage(stage, cache, out)
    protocol = (CPU_STAGES | GPU_STAGES)[stage]
    config = STUDIES[protocol]
    out.mkdir(parents=True, exist_ok=False)
    def arm(phase, name, seed, dest, rate=None):
        cmd = [sys.executable, str(HERE / "train.py"), "--protocol", protocol,
               "--phase", phase, "--arm", name, "--seed", str(seed),
               "--cache", str(cache), "--output", str(dest)]
        if rate is not None:
            cmd.extend(["--matrix-lr", str(rate)])
        subprocess.run(cmd, check=True)

    def pair(phase, seed, order, paths, rates=None):
        for name in order:
            arm(phase, name, seed, paths[name], rates[name] if rates else None)
        return paired_summary(*(read_run(paths[name]) for name in ARMS))

    check = "cpu-check" if stage in CPU_STAGES else "smoke"
    summary = pair(check, 42, ARMS, {n: out / check / n for n in ARMS})
    if check == "smoke":
        for name in ARMS:
            meta, _ = read_run(out / check / name)
            check_protocol(meta, config, "eval")
    (out / "pair.json").write_text(json.dumps(summary, indent=2) + "\n")
    if stage not in STUDIES:
        return summary
    for i in range(len(config["adamw_rates"])):
        for name in (ARMS if i % 2 == 0 else reversed(ARMS)):
            rate = config[name + "_rates"][i]
            arm("screen", name, config["screen_seed"], out / "screen" / screen_name(name, rate), rate)
    rates, hashes = freeze(out, config)
    arm("reference", "adamw", config["reference_seed"], out / "reference", rates["adamw"])
    with (out / "frozen.json").open("x") as lock:
        json.dump(reference_lock(out, rates, hashes, config), lock, sort_keys=True, indent=2)
    for i, seed in enumerate(config["confirmation_seeds"]):
        paths = {name: out / "confirm" / f"{name}-{seed}" for name in ARMS}
        pair("confirm", seed, ARMS if i % 2 == 0 else reversed(ARMS), paths, rates)
    return {"decision": report(out, config)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=(*CPU_STAGES, *GPU_STAGES))
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run_stage(args.stage, args.cache, args.output), indent=2))
