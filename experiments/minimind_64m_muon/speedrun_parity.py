"""Compare one synthetic 16-document update on the actual 115M CPU model before clipping."""
import argparse
import json
import math
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

import train
from speedrun import CONFIG


def compare(cache, include_static=False):
    model = train.load_model(cache, 42, CONFIG)
    train.partition(model, CONFIG)
    # Recompute activations in both CPU passes to bound memory at 512 positions.
    for block in model.model.layers:
        block.forward = partial(checkpoint, block.forward, use_reentrant=False)
    # Stress exact boundaries, internal masked IDs, uneven weights and a full-width row.
    lengths = [512, 8, 247, 97, 201, 129, 465, 33, 258, 16, 403, 254, 396, 128, 317, 65]
    raw = np.zeros((CONFIG["effective_batch"], CONFIG["sequence_length"]), dtype="<u2")
    rng = np.random.default_rng(42)
    for row, length in zip(raw, lengths, strict=True):
        row[0], row[length - 1] = 1, 2
        row[1:length - 1] = rng.integers(3, 6400, size=length - 2)
    raw[2, 5:21] = 0

    def backward(grouped):
        model.zero_grad(set_to_none=True)
        losses = []
        with sdpa_kernel(SDPBackend.MATH):
            count, slots = train.accumulate(model, raw, CONFIG["microbatch"], "cpu", grouped=grouped, losses=losses)
        gradients = [p.grad.detach() for p in model.parameters()]
        return count, slots, math.fsum(x.item() for x in losses), gradients

    targets, full, a, fixed = backward(False)
    kept, trimmed, b, grouped = backward(True)
    error_sq = norm_sq = maximum = 0.
    for x, y in zip(fixed, grouped, strict=True):
        diff = x - y
        error_sq += torch.linalg.vector_norm(diff, dtype=torch.float64).item() ** 2
        norm_sq += torch.linalg.vector_norm(x, dtype=torch.float64).item() ** 2
        maximum = max(maximum, diff.abs().max().item())
    relative = math.sqrt(error_sq / norm_sq)
    result = dict(kind="synthetic-cpu-fp32", parameters=sum(g.numel() for g in fixed),
                  valid_targets=targets, grouped_targets=kept, fixed_positions=full, grouped_positions=trimmed,
                  fixed_ce=a, grouped_ce=b, relative_gradient_l2_error=relative, max_abs_gradient_error=maximum)
    if not (targets == kept == np.count_nonzero(raw[:, 1:]) and trimmed < full
            and abs(a - b) <= 1e-5 and relative <= 1e-4 and maximum <= 1e-4):
        raise ValueError(f"CPU gradient parity failed: {result}")
    if include_static:
        # Reuse the grouped arm's grad storage, with all its prior contents cleared.
        from graph_worker import Accumulator, check_model
        from speedrun_graph import GPU, PLANS

        check_model(model, raw.shape[1])
        staged = Accumulator(model, "static", PLANS[GPU], "cpu")
        model.zero_grad(set_to_none=False)
        buffers = [p.grad for p in model.parameters()]
        with sdpa_kernel(SDPBackend.MATH):
            losses = staged(raw)
        static_ce = math.fsum(x.item() for x in losses)
        if (not math.isfinite(static_ce) or abs(static_ce - a) > 1e-6
                or any(p.grad is not buf or not torch.equal(p.grad, ref)
                       for p, buf, ref in zip(model.parameters(), buffers, fixed, strict=True))):
            raise ValueError("Full-width static loss, gradient storage or gradient values differ")
        result.update(static_ce=static_ce, static_gradients_identical=True,
                      static_micro_targets=[int(np.count_nonzero(rows[:, 1:]))
                                            for rows in np.split(raw, len(raw) // CONFIG["microbatch"])])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--include-static", action="store_true", help="Also check the graph diagnostic's eager staging")
    args = parser.parse_args()
    print(json.dumps(compare(args.cache, args.include_static), indent=2, allow_nan=False))
