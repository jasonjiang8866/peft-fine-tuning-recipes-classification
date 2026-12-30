"""Run one MiniMind-3 arm. GPU experiments and CPU integration checks use distinct profiles."""
import argparse
from contextlib import ExitStack, nullcontext
import hashlib
import importlib.util
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from torch.nn.attention import SDPBackend, sdpa_kernel

import speedrun
from prepare_data import OFFICIAL_SPLITS, sha, verify
from protocol import HERE, P, PROTOCOL_FILE, STUDIES, check_parameters, fingerprint


def load_model(cache, seed, config=P):
    source = cache / "model/model_minimind.py"
    verify(source, P["model_files"][source.name])
    spec = importlib.util.spec_from_file_location("pinned_minimind", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(seed)
    model_config = module.MiniMindConfig(num_hidden_layers=config.get("num_hidden_layers", 8), use_moe=False)
    return module.MiniMindForCausalLM(model_config)


def partition(model, config=P):
    if model.model.embed_tokens.weight is not model.lm_head.weight:
        raise ValueError("The pinned model requires a tied embedding and head")
    matrices = []
    for layer in model.model.layers:
        for container, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                                 (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
            matrices.extend(getattr(container, name).weight for name in names)
    ids = {id(p) for p in matrices}
    named = list(model.named_parameters())
    aux = [p for _, p in named if id(p) not in ids]
    if (len(ids) != len(matrices)
            or any(not p.requires_grad for _, p in named) or any(p.ndim != 2 for p in matrices)
            or ids | {id(p) for p in aux} != {id(p) for _, p in named}):
        raise ValueError("Unexpected trainable parameter partition")
    audit = [{"name": name, "shape": list(p.shape), "elements": p.numel(),
              "group": "matrix" if id(p) in ids else "aux"} for name, p in named]
    check_parameters(audit, config)
    return matrices, aux, audit


def weights_sha(model):
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        digest.update(name.encode() + b"\0")
        digest.update(p.detach().cpu().contiguous().numpy().data)
    return digest.hexdigest()


def optimizers(arm, matrices, aux, rate):
    wd = P["weight_decay"]
    if arm == "adamw":
        return [torch.optim.AdamW([{"params": matrices, "lr": rate},
                                   {"params": aux, "lr": P["aux_lr"]}], weight_decay=wd)]
    return [torch.optim.Muon(matrices, lr=rate, weight_decay=wd, momentum=0.95, nesterov=True,
                             ns_steps=5, adjust_lr_fn=None),
            torch.optim.AdamW(aux, lr=P["aux_lr"], weight_decay=wd)]


def lr_scale(step, config=P):
    warmup, horizon = config["warmup_updates"], config["max_updates"]
    if step <= warmup:
        return step / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (horizon - warmup)))


def tensor_batch(raw, device):
    ids = torch.from_numpy(raw.astype(np.int64)).to(device)
    return ids, ids.masked_fill(ids == 0, -100)


def grouped_batches(raw, micro):
    """Only reorder within one optimizer update. Keep the last nonzero token, including EOS."""
    if micro <= 0 or len(raw) % micro or not np.all(np.any(raw[:, 1:] != 0, axis=1)):
        raise ValueError("Expected full microbatches and a target on every row")
    # Counting nonzeros would truncate rows with an embedded, masked ID 0.
    lengths = raw.shape[1] - np.argmax(raw[:, ::-1] != 0, axis=1)
    order = np.argsort(lengths, kind="stable")
    align = speedrun.PLAN["alignment"]
    for group in order.reshape(-1, micro):
        stop = (int(lengths[group[-1]]) + align - 1) // align * align
        yield raw[group, :stop]


def precision(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()


def accumulate(model, raw, micro, device, *, grouped=False, losses=None):
    """Backpropagate one update, weighting each microbatch by its share of valid labels."""
    count = int(np.count_nonzero(raw[:, 1:]))
    batches = (grouped_batches(raw, micro) if grouped else
               (raw[j:j + micro] for j in range(0, len(raw), micro)))
    processed = positions = 0
    for sub in batches:
        valid = int(np.count_nonzero(sub[:, 1:]))
        processed += valid
        positions += sub.size
        ids, labels = tensor_batch(sub, device)
        with precision(device):
            loss = model(ids, labels=labels).loss * (valid / count)
        loss.backward()
        if losses is not None:
            losses.append(loss.detach())
    if processed != count:
        raise ValueError("Lost training targets within an update")
    return count, positions


@torch.inference_mode()
def evaluate(model, rows, micro, device):
    model.eval()
    nll = torch.zeros((), dtype=torch.float64, device=device)
    tokens = 0
    for start in range(0, len(rows), micro):
        raw = rows[start:start + micro]
        count = int(np.count_nonzero(raw[:, 1:]))
        ids, labels = tensor_batch(raw, device)
        with precision(device):
            loss = model(ids, labels=labels).loss
        nll += loss.detach().double() * count
        tokens += count
    model.train()
    if not tokens:
        raise ValueError("No valid validation targets")
    value = nll.item() / tokens
    if not math.isfinite(value):
        raise ValueError("Nonfinite validation loss")
    return value, tokens


def profile(args, config=P):
    phase, rate = args.phase, args.matrix_lr
    if phase.startswith("scale-"):
        from cross_scale import training_profile
        return training_profile(args, config)
    if getattr(args, "scale_slot", None) is not None:
        raise ValueError("A cross-scale slot requires a cross-scale phase")
    if phase in speedrun.PHASES:
        if config != speedrun.CONFIG or args.layout not in speedrun.LAYOUTS or rate is not None:
            raise ValueError("Speedrun requires dense115m, a layout and the frozen rates")
        return speedrun.PLAN["rates"][args.arm], speedrun.steps(phase, args.seed)
    if getattr(args, "layout", None) is not None:
        raise ValueError("Layout selection is exclusive to the speedrun")
    default_rate = config["aux_lr"] if args.arm == "adamw" else config["smoke_muon_lr"]
    if phase in {"smoke", "cpu-check"}:
        rate = default_rate
    elif rate not in config[args.arm + "_rates"]:
        raise ValueError("Use a preregistered matrix LR")
    if phase == "screen" and args.seed != config["screen_seed"]:
        raise ValueError("Wrong screen seed")
    if phase == "reference" and (args.seed != config["reference_seed"] or args.arm != "adamw"):
        raise ValueError("Calibration requires the independent AdamW reference")
    if phase == "confirm" and args.seed not in config["confirmation_seeds"]:
        raise ValueError("Unexpected confirmation seed")
    steps = {"cpu-check": 2, "smoke": config["smoke_updates"], "screen": config["screen_updates"],
             "reference": config["max_updates"], "confirm": config["max_updates"]}[phase]
    return rate, steps


def gpu_info():
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Expected one CUDA GPU supporting native bf16")
    gpu = torch.cuda.get_device_properties(0)
    query = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,driver_version",
                                     "--format=csv,noheader,nounits"], text=True).splitlines()
    if len(query) != 1:
        raise RuntimeError("Expose a single physical GPU to this paired benchmark")
    uuid, driver = (s.strip() for s in query[0].split(","))
    return dict(name=gpu.name, uuid=uuid, driver=driver, capability=list(torch.cuda.get_device_capability(0)),
                memory_bytes=gpu.total_memory)


def profile_next(args, step, indices, train, model, opts, micro, device):
    """Capture one new batch, after freezing the last check and all unprofiled timings."""
    from training_timeline import analyze, capture

    def update(region):
        with region("prepare"):
            groups = [g for opt in opts for g in opt.param_groups]
            for group, base in zip(groups, (speedrun.PLAN["rates"][args.arm], P["aux_lr"]), strict=True):
                group["lr"] = base * lr_scale(step, speedrun.CONFIG)
            raw = train[indices]
        with region("accumulate"):
            counts = accumulate(model, raw, micro, device, grouped=args.layout == "grouped")
        with region("clip"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), P["grad_clip"], error_if_nonfinite=True)
        names = ["muon", "adamw"] if args.arm == "muon" else ["adamw"]
        for name, opt in zip(names, opts, strict=True):
            with region(name):
                opt.step()
                opt.zero_grad(set_to_none=True)
        return counts

    valid, positions, trace = capture(device, update)
    analyze(trace, args.arm, device)
    payload = dict(cell=f"{args.layout}-{args.arm}", step=step, valid_targets=valid,
                   input_positions=positions, order_sha256=hashlib.sha256(indices).hexdigest(), trace=trace)
    path = args.output / "timeline.json"
    path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
    return sha(path)


def run(args):
    config = STUDIES[args.protocol]
    rate, steps = profile(args, config)
    race = args.phase in speedrun.PHASES
    diagnostic = getattr(args, "profile_next", False)
    slot = getattr(args, "graph_race_slot", None)
    mode = None
    if slot is not None:
        import graph_race
        from graph_worker import RaceAccumulator
        if not race or diagnostic or args.layout != "fixed":
            raise ValueError("Graph Speedrun requires an unprofiled fixed-width speedrun cell")
        mode = graph_race.execution(args.phase, args.seed, slot, args.arm)
    if diagnostic and args.phase not in ("speed-smoke", "speed-cpu"):
        raise ValueError("Profiling is restricted to unscored Speedrun checks")
    cpu = args.phase in ("cpu-check", "speed-cpu", "scale-cpu")
    device = "cpu" if cpu else "cuda"
    gpu = None if cpu else gpu_info()
    sync = (lambda: None) if cpu else torch.cuda.synchronize
    manifest_path = args.cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (manifest["protocol_sha256"] != sha(PROTOCOL_FILE) or manifest["model_revision"] != P["model_revision"]
            or (race and not cpu and manifest["dataset_revision"] != P["dataset_revision"])
            or (manifest["kind"] == "official" and manifest["splits"] != OFFICIAL_SPLITS)
            or (not cpu and (manifest["kind"] != "official" or manifest["dataset_sha256"] != P["dataset_sha256"]
                             or manifest["sequence_length"] != P["sequence_length"]))):
        raise ValueError("Data manifest does not match the requested protocol")
    split = "tune" if args.phase == "screen" else "eval"
    def read_split(name):
        entry = manifest["splits"][name]
        path = args.cache / f"{name}.bin"
        verify(path, entry["sha256"])
        return np.memmap(path, mode="r", dtype="<u2", shape=(entry["documents"], manifest["sequence_length"]))
    train, val = read_split("train"), read_split(split)
    if not cpu and len(val) != P["heldout_documents"]:
        raise ValueError("Incomplete held-out split")
    if cpu:
        train, val = train[:, :32], val[:5, :32]
    batch, micro, every = (4, 2, 1) if cpu else (P["effective_batch"], P["microbatch"], P["eval_every"])
    documents = (steps + int(diagnostic)) * batch
    if len(train) < documents or batch % micro:
        raise ValueError("Incompatible batch size or insufficient unique training documents")
    selected = np.random.default_rng(args.seed).permutation(len(train))[:documents].astype("<i8")
    order = selected[:steps * batch]
    if mode:
        graph_race.check_inputs(args.phase, args.seed, sha(manifest_path), hashlib.sha256(order).hexdigest(), gpu)
    if args.phase.startswith("scale-"):
        from cross_scale import check_inputs
        check_inputs(args.phase.removeprefix("scale-"), args.scale_slot, sha(manifest_path),
                     hashlib.sha256(order).hexdigest(), gpu)
    model = load_model(args.cache, args.seed, config)
    if race and (model.config.dropout or any(not b.self_attn.is_causal for b in model.model.layers)):
        raise ValueError("Trimming requires dropout-free causal attention")
    initial_sha = weights_sha(model)
    model.to(device)
    matrices, aux, audit = partition(model, config)
    args.output.mkdir(parents=True, exist_ok=False)
    backend = SDPBackend.MATH if cpu else SDPBackend.FLASH_ATTENTION
    with sdpa_kernel(backend), (args.output / "eval.jsonl").open("x", buffering=1) as trace, ExitStack() as stack:
        baseline, val_tokens = evaluate(model, val, micro, device)
        replay = None
        def record(step, ce, training_s, wall_s, seen_tokens):
            trace.write(json.dumps(dict(step=step, val_loss=ce, train_s=training_s, wall_s=wall_s,
                                        train_tokens=seen_tokens, val_tokens=val_tokens,
                                        **({"training_replays": replay.training_replays if replay else 0} if mode else {}),
                                        **({"input_positions": positions} if race else {})), allow_nan=False) + "\n")
        positions = 0
        record(0, baseline, 0., 0., 0)
        if not cpu:
            torch.cuda.reset_peak_memory_stats()
        sync()
        begin = segment = time.perf_counter()
        if mode and not cpu:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            stack.enter_context(torch.cuda.stream(stream))
        if mode in ("static", "graph"):
            replay = RaceAccumulator(model, device, train, order, args.phase != "speed-confirm")
        opts = optimizers(args.arm, matrices, aux, rate)
        groups = [group for opt in opts for group in opt.param_groups]
        opt_settings = [{k: v for k, v in group.items() if k != "params"} for group in groups]
        elapsed, seen_tokens = 0., 0
        # Sample the GPU stream only during the unscored smoke. Read after the normal validation sync.
        events = []
        for step in range(1, steps + 1):
            sample = not mode and args.phase == "speed-smoke" and step > 4
            if sample:
                start, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                start.record()
            for group, base in zip(groups, (rate, P["aux_lr"]), strict=True):
                group["lr"] = base * lr_scale(step, config)
            raw = train[order[(step - 1) * batch:step * batch]]
            if replay:
                count, slots = replay.update(step, raw)
            else:
                count, slots = accumulate(model, raw, micro, device, grouped=race and args.layout == "grouped")
            positions += slots
            if sample:
                middle.record()
            torch.nn.utils.clip_grad_norm_(model.parameters(), P["grad_clip"], error_if_nonfinite=True)
            for opt in opts:
                opt.step()
                opt.zero_grad(set_to_none=replay is None)
            if sample:
                end.record()
                events.append((start, middle, end))
            seen_tokens += count
            if step % every == 0:
                sync()
                elapsed += time.perf_counter() - segment
                ce, _ = replay.evaluate(val, micro) if replay else evaluate(model, val, micro, device)
                sync()
                record(step, ce, elapsed, time.perf_counter() - begin, seen_tokens)
                segment = time.perf_counter()
        if mode:
            evidence = replay.finish() if replay else {}
            sync()
    source = subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()
    code_files = ["train.py", "prepare_data.py", "report.py", "run.py", "configs/protocol.json", "configs/splits.json"]
    code_files.append("protocol.py")
    if args.protocol in ("extended", "dense115m"):
        code_files.append("configs/extended.json")
    if args.protocol == "dense115m":
        code_files.append("configs/dense115m.json")
    if race:
        code_files.extend(["speedrun.py", "configs/speedrun.json"])
    if args.phase.startswith("scale-"):
        code_files.extend(["cross_scale.py", "configs/cross_scale.json"])
    code_hashes = {name: sha(HERE / name) for name in code_files}
    meta = dict(phase=args.phase, arm=args.arm, matrix_lr=rate, seed=args.seed, updates=steps, eval_every=every,
                batch=batch, microbatch=micro, sequence_length=train.shape[1], data_kind=manifest["kind"],
                split=split, val_documents=len(val), valid_training_tokens=seen_tokens, gpu=gpu, device=device,
                dtype="fp32" if cpu else "bf16-autocast-fp32-weights", sdpa=backend.name, git_sha=source, code_hashes=code_hashes,
                versions=dict(python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                              transformers=transformers.__version__, numpy=np.__version__),
                peak_vram_bytes=None if cpu else torch.cuda.max_memory_allocated(),
                model_revision=P["model_revision"], manifest_sha256=sha(manifest_path), protocol_sha256=fingerprint(config),
                initial_sha256=initial_sha, final_sha256=weights_sha(model), order_sha256=hashlib.sha256(order).hexdigest(),
                parameters=audit, optimizer_settings=opt_settings, eval_sha256=sha(args.output / "eval.jsonl"))
    if race:
        meta.update(layout=args.layout, input_positions=positions)
    if mode:
        meta["graph_race"] = dict(slot=slot, mode=mode, **evidence)
        code_hashes.update({name: sha(HERE / name) for name in graph_race.EXTRA_FILES})
    if args.phase.startswith("scale-"):
        meta.update(scale_slot=args.scale_slot, input_positions=positions)
    if events:
        meta["smoke_ms"] = dict(samples=len(events),
                                input_forward_backward=sum(a.elapsed_time(b) for a, b, _ in events) / len(events),
                                clip_optimizer=sum(b.elapsed_time(c) for _, b, c in events) / len(events))
    if meta["initial_sha256"] == meta["final_sha256"]:
        raise ValueError("Weights did not change")
    if diagnostic:
        indices = selected[steps * batch:]
        code_hashes["training_timeline.py"] = sha(HERE / "training_timeline.py")
        with sdpa_kernel(backend):
            meta["timeline_sha256"] = profile_next(args, steps + 1, indices, train, model, opts, micro, device)
    receipt = args.output / "run.tmp"
    receipt.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    receipt.replace(args.output / "run.json")
    print(f"{args.phase} {args.arm} seed={args.seed}: {baseline:.6f} -> {ce:.6f}, {seen_tokens} target tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("adamw", "muon"), required=True)
    parser.add_argument("--protocol", choices=STUDIES, default="study")
    parser.add_argument("--phase", choices=("cpu-check", "smoke", "screen", "reference", "confirm",
                                           "scale-cpu", "scale-pilot", "scale-confirm",
                                           *speedrun.PHASES), required=True)
    parser.add_argument("--scale-slot", type=int)
    parser.add_argument("--graph-race-slot", type=int)
    parser.add_argument("--layout", choices=speedrun.LAYOUTS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--matrix-lr", type=float)
    parser.add_argument("--profile-next", action="store_true")
    run(parser.parse_args())
