"""One fresh process per unscored fixed-shape MiniMind diagnostic cell."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time
from types import MethodType

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import speedrun
import speedrun_graph as study
import train
from prepare_data import sha, verify
from protocol import HERE, P


def dense_forward(core, input_ids, attention_mask=None, past_key_values=None, use_cache=False):
    """Pinned, dropout-free training path. The RoPE scalar guard runs once before capture."""
    if attention_mask is not None or past_key_values is not None or use_cache:
        raise ValueError("Only dense training without an attention mask or KV cache is supported")
    width = input_ids.shape[1]
    x = core.dropout(core.embed_tokens(input_ids))
    pos = (core.freqs_cos[:width], core.freqs_sin[:width])
    presents = []
    for layer in core.layers:
        x, present = layer(x, pos)
        presents.append(present)
    return core.norm(x), presents, x.new_zeros(())


def check_model(model, width):
    core = model.model
    if (model.config.dropout or model.config.use_moe or not model.training
            or any(not b.self_attn.is_causal or not b.self_attn.flash for b in core.layers)
            or core.freqs_cos.shape != core.freqs_sin.shape or len(core.freqs_cos) < width
            or core.freqs_cos[0, 0].item() != 1 or core.freqs_sin[0, 0].item() != 0
            or not all(torch.isfinite(x[:width]).all().item() for x in (core.freqs_cos, core.freqs_sin))):
        raise ValueError("Expected initialized RoPE and dense causal attention without dropout")


def target_counts(raw, micro):
    counts = np.count_nonzero(raw[:, 1:].reshape(len(raw) // micro, micro, -1), axis=(1, 2))
    if np.any(counts == 0):
        raise ValueError("Microbatch has no shifted targets")
    return counts


class StaticBatch:
    """Stable addresses, fresh IDs, labels and valid-target shares on every replay."""

    def __init__(self, plan, device):
        self.device, self.micro = device, plan["micro"]
        self.ids = torch.empty((plan["batch"], plan["width"]), dtype=torch.long, device=device)
        self.labels = torch.empty_like(self.ids)
        self.shares = torch.empty(plan["batch"] // self.micro, dtype=torch.float32, device=device)

    def stage(self, raw):
        if raw.shape != self.ids.shape:
            raise ValueError("Expected a complete fixed-width batch")
        counts = target_counts(raw, self.micro)
        self.ids.copy_(torch.from_numpy(raw.astype(np.int64)))
        self.labels.copy_(self.ids).masked_fill_(self.ids == 0, -100)
        self.shares.copy_(torch.from_numpy((counts / counts.sum()).astype(np.float32)))

    def backward(self, model):
        losses = []
        for j, start in enumerate(range(0, len(self.ids), self.micro)):
            part = slice(start, start + self.micro)
            with train.precision(self.device):
                loss = model(self.ids[part], labels=self.labels[part]).loss * self.shares[j]
            loss.backward()
            losses.append(loss.detach())
        return losses


class Accumulator:
    def __init__(self, model, mode, plan, device):
        self.model, self.mode, self.plan, self.device = model, mode, plan, device
        self.static = StaticBatch(plan, device) if mode in ("static", "graph") else None
        self.graph = None
        self.replays = 0
        self.native = model.model.forward
        if mode != "native":
            model.model.forward = MethodType(dense_forward, model.model)

    def capture(self):
        if self.mode != "graph":
            return 0.
        if self.device != "cuda" or self.graph is not None:
            raise ValueError("Capture requires a fresh CUDA arm")
        # Warm-up left zeroed, allocated grads. The captured backward adds into those
        # buffers. Both static arms keep and clear the same grads outside the graph.
        self.addresses = self.storage_addresses()
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.losses = self.static.backward(self.model)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        self.check_addresses()
        return elapsed

    def storage_addresses(self):
        # Replay reads the original parameter, RoPE and input addresses and writes
        # into preallocated gradients. Check outside the measured replay loop.
        core = self.model.model
        tensors = [self.static.ids, self.static.labels, self.static.shares, core.freqs_cos, core.freqs_sin]
        for p in self.model.parameters():
            if p.grad is None:
                raise ValueError("Missing preallocated gradient")
            tensors.extend((p, p.grad))
        return tuple(t.data_ptr() for t in tensors)

    def check_addresses(self):
        if self.graph is not None and self.addresses != self.storage_addresses():
            raise ValueError("Captured tensor storage changed")

    def __call__(self, raw):
        if self.static is None:
            losses = []
            train.accumulate(self.model, raw, self.plan["micro"], self.device, losses=losses)
            return losses
        self.static.stage(raw)
        if self.graph is None:
            return self.static.backward(self.model)
        self.graph.replay()
        self.replays += 1
        return self.losses

    def probe(self, batch, raw):
        # Run an independent, unmodified eager backward at the CURRENT weights.
        # Detach the captured grad references temporarily, never their storage.
        params = list(self.model.parameters())
        saved = [p.grad for p in params]
        candidate = self.model.model.forward
        self.model.zero_grad(set_to_none=True)
        self.model.model.forward = self.native
        ref_losses = []
        try:
            train.accumulate(self.model, raw, self.plan["micro"], self.device, losses=ref_losses)
            ref = [p.grad.detach() for p in params]
        finally:
            self.model.model.forward = candidate
            for p, grad in zip(params, saved, strict=True):
                p.grad = grad
        losses = self(raw)
        self.check_addresses()
        norm = lambda x: torch.linalg.vector_norm(x, dtype=torch.float64)
        native_l2 = norm(torch.stack([norm(g) for g in ref]))
        delta_l2 = norm(torch.stack([norm(g - p.grad) for g, p in zip(ref, params, strict=True)]))
        result = dict(batch=batch, native_ce=sum(ref_losses).item(), candidate_ce=sum(losses).item(),
                      native_l2=native_l2.item(), delta_l2=delta_l2.item(),
                      parameters=sum(g.numel() for g in ref))
        self.model.zero_grad(set_to_none=self.static is None)
        return result


class RaceAccumulator(Accumulator):
    """Use the diagnostic's exact input path. Only the unscored check runs probes."""

    def __init__(self, model, device, train_rows, order, smoke):
        cuda = device == "cuda"
        plan = study.PLANS[study.GPU if cuda else study.CPU]
        check_model(model, plan["width"])
        super().__init__(model, "graph" if cuda else "static", plan, device)
        self.capture_ms = 0.
        self.probes = []
        self.training_replays = 0
        self.probe_batches = [train_rows[ix] for ix in order.reshape(-1, plan["batch"])[:2]] if smoke else []

    def update(self, step, raw):
        if step == self.plan["warmup"] + 1:
            self.capture_ms = self.capture()
            if self.probe_batches:
                self.probes = [self.probe(i, self.probe_batches[i]) for i in (0, 1, 0)]
        before = self.replays
        self(raw)
        self.training_replays += self.replays - before
        return int(np.count_nonzero(raw[:, 1:])), raw.size

    def evaluate(self, val, micro):
        self.check_addresses()
        candidate = self.model.model.forward
        self.model.model.forward = self.native
        try:
            return train.evaluate(self.model, val, micro, self.device)
        finally:
            self.model.model.forward = candidate
            self.check_addresses()

    def finish(self):
        if self.probe_batches:
            self.probes.append(self.probe(0, self.probe_batches[0]))
            study.check_probes(self.probes, self.plan)
        self.check_addresses()
        self.model.model.forward = self.native
        return dict(capture_ms=self.capture_ms, training_replays=self.training_replays,
                    probe_replays=self.replays - self.training_replays, probes=self.probes)


def dataset(cache, plan):
    manifest = cache / "manifest.json"
    verify(manifest, plan["manifest_sha256"])
    info = json.loads(manifest.read_text())
    if (info["kind"] != plan["kind"] or info["sequence_length"] != plan["width"]
            or info["protocol_sha256"] != sha(HERE / "configs/protocol.json")):
        raise ValueError("Unexpected graph data provenance")

    def read(name):
        path = cache / f"{name}.bin"
        split = info["splits"][name]
        verify(path, split["sha256"])
        return np.memmap(path, mode="r", dtype="<u2", shape=(split["documents"], plan["width"]))

    rows, val = read("train"), read("eval")
    n = (plan["warmup"] + plan["samples"]) * plan["batch"]
    order = np.random.default_rng(study.SEED).permutation(len(rows))[:n].astype("<i8")
    digest = hashlib.sha256(order).hexdigest()
    if digest != plan["order_sha256"]:
        raise ValueError("Unexpected document order")
    return rows, val, order.reshape(-1, plan["batch"]), digest


def measure(model, opts, mode, plan, device, rows, order):
    cuda = device == "cuda"
    acc = Accumulator(model, mode, plan, device)
    groups = [g for opt in opts for g in opt.param_groups]
    rates = (speedrun.PLAN["rates"]["muon"], P["aux_lr"])

    def update(i, markers=None):
        if markers:
            markers[0].record()
        for group, base in zip(groups, rates, strict=True):
            group["lr"] = base * train.lr_scale(i + 1, speedrun.CONFIG)
        acc(rows[order[i]])
        if markers:
            markers[1].record()
        torch.nn.utils.clip_grad_norm_(model.parameters(), P["grad_clip"], error_if_nonfinite=True)
        for opt in opts:
            opt.step()
            opt.zero_grad(set_to_none=acc.static is None)
        if markers:
            markers[2].record()

    for i in range(plan["warmup"]):
        update(i)
    capture_ms = acc.capture()
    probes = [acc.probe(i, rows[order[i]]) for i in (0, 1, 0)]
    timing = None
    first = acc.replays
    events = [None] * plan["samples"]
    if cuda:
        events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in events]
        for triple in events:
            for event in triple:
                event.record()  # Initialize the lazy events before the window.
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter_ns()
    for i, markers in enumerate(events, start=plan["warmup"]):
        update(i, markers)
    if cuda:
        torch.cuda.synchronize()
        elapsed = (time.perf_counter_ns() - begin) / 1e6
        timing = dict(wall_ms=elapsed, capture_ms=capture_ms, peak_bytes=torch.cuda.max_memory_allocated(),
                      events_ms=[[a.elapsed_time(b), b.elapsed_time(c)] for a, b, c in events])
    replays = acc.replays - first
    acc.check_addresses()
    probes.append(acc.probe(0, rows[order[0]]))
    study.check_probes(probes, plan)
    model.model.forward = acc.native
    return probes, timing, replays


def run(args):
    stage = args.stage
    mode = study.schedule(stage)[args.block][args.slot]
    plan = study.PLANS[stage]
    cuda = stage == study.GPU
    device = "cuda" if cuda else "cpu"
    hw = train.gpu_info() if cuda else None
    if cuda and hw["name"] != study.GPU_NAME:
        raise ValueError("This experiment requires a single RTX 4090")
    rows, val, order, digest = dataset(args.cache, plan)
    counts = [target_counts(rows[ix], plan["micro"]).tolist() for ix in order]
    model = train.load_model(args.cache, study.SEED, speedrun.CONFIG)
    initial = train.weights_sha(model)
    model.to(device).train()
    check_model(model, plan["width"])
    matrices, aux, audit = train.partition(model, speedrun.CONFIG)
    opts = train.optimizers("muon", matrices, aux, speedrun.PLAN["rates"]["muon"])
    backend = SDPBackend.FLASH_ATTENTION if cuda else SDPBackend.MATH
    stream = torch.cuda.Stream() if cuda else None
    if cuda:
        stream.wait_stream(torch.cuda.current_stream())
    with sdpa_kernel(backend), (torch.cuda.stream(stream) if cuda else nullcontext()):
        probes, timing, replays = measure(model, opts, mode, plan, device, rows, order)
        ce, _ = train.evaluate(model, val, plan["micro"], device)
    if cuda:
        torch.cuda.current_stream().wait_stream(stream)
    revision = subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()
    result = dict(provenance=study.provenance(stage), block=args.block, slot=args.slot, mode=mode,
                  manifest_sha256=sha(args.cache / "manifest.json"), git_sha=revision, order_sha256=digest,
                  device=device, gpu=hw, sdpa=backend.name, dtype="bf16" if cuda else "fp32",
                  versions=dict(python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                                transformers=train.transformers.__version__, numpy=np.__version__),
                  parameters=sum(p["elements"] for p in audit), initial_sha256=initial, final_sha256=train.weights_sha(model),
                  targets=counts, probes=probes, eval_ce=ce, timing=timing, measured_replays=replays)
    dest = args.output / f"block-{args.block}" / mode
    dest.mkdir(parents=True, exist_ok=False)
    tmp = dest / "run.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(dest / "run.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=study.PLANS, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block", type=int, required=True)
    parser.add_argument("--slot", type=int, required=True)
    run(parser.parse_args())
