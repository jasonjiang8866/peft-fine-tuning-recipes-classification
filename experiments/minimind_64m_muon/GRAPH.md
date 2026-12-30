# MiniMind Speedrun · fixed-shape CUDA Graph diagnostic

[Run 02 timing diagnosis](../../docs/MiniMind-115M-Run02-Diagnosis.html) ·
[Interactive profile and experiment guide](../../docs/MiniMind-115M-Graph.html) ·
[Speedrun protocol](SPEEDRUN.md) · [Frozen settings](configs/graph.json)

**Question.** Does replaying one update's forward and backward work reduce
the time for an entire fixed-length Muon update on an RTX 4090? Both new
stages are **unscored**. The target, grouped confirmation, seeds and scoring
code are unchanged.

## Evidence behind the test

In [the four-cell profile](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/51050174136),
fixed and grouped Muon averaged 306.349 and 305.532 ms in the CUDA event
windows on updates 5–20. Grouping removed 46.52% of input positions over
updates 1–20. Both layouts retained 72,213 shifted targets.

In the separate trace of update 21, grouping reduced recorded device
activity by 47.46 ms. The time outside that activity grew by 39.51 ms.
Profiler overhead is substantial. A gap can include host work, waits or
unobserved activity. These observations motivate a controlled test of
dispatch overhead. They do not identify its cause.

## Four ways to run the same update

| Mode | Change from preceding row | Useful comparison |
| --- | --- | --- |
| `native` | Original MiniMind and fixed `train.accumulate` | End-to-end reference |
| `hoisted` | Validate RoPE once and run the dense, causal training path | Effect of specializing the backbone and removing a repeated scalar read |
| `static` | Reuse input, label, coefficient and gradient storage under eager execution | Combined effect of staging and gradient reuse |
| `graph` | Replay the staged forward and backward work in a single CUDA Graph | Incremental effect of replay with identical staging |

The [pinned model](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/model/model_minimind.py)
reads a RoPE tensor in a Python condition on every forward. A device scalar
read is incompatible with [CUDA capture](https://docs.pytorch.org/docs/2.9/notes/cuda.html#constraints).
The specialized path checks initialized, finite buffers before training,
uses the original layers and LM head, and accepts only dropout-free dense
training without masks or KV caches. The original source stays hash-checked
and unchanged. Evaluation and the reference probes use the native path.

The two static modes refresh every ID, masked label and FP32 microbatch
weight before each update. Weight each mean CE by its fraction of valid
shifted targets, including EOS. Ignore ID 0 everywhere. Store the weights in a device tensor
so replay picks up new values. Clip once per update, step Muon and
auxiliary AdamW, and clear gradients outside capture. The two static arms
zero buffers in place. The native and hoisted arms set gradients to None.

## Protocol and interpretation

- One physical RTX 4090, seed 42, 115,533,888 FP32 parameters, BF16
  autocast and Flash SDPA. Each process starts from random initialization
  with the same verified order and learning-rate schedule. Matrix LR is
  0.01 and auxiliary LR is 0.0005 before schedule scaling.
- Repeat four times on the same seed, rotating each mode through every
  position with the existing balanced order. The 16 fresh processes are
  timing repetitions on one trajectory. They supply no independent evidence
  about generalization across seeds.
- Four real updates warm up the same side stream. Capture includes four
  forward/backward microbatches of 4 × 512. The eager optimizer sees
  current weights and gradients. Capture consumes no training update.
  A capture or replay error fails the stage. There is no eager fallback.
- Before timing, compare A/B/A at the current weights against fresh native
  forward/backward passes. A and B are the first two batches with distinct
  microbatch counts. Repeat A after update 20. Probes never step an optimizer.
  Check every pre-clip gradient via the global L2 error divided by the
  reference L2 norm. The GPU bounds are 0.01 relative gradient error,
  0.0001 nats absolute batch CE error and 0.05 nats final validation CE
  difference from native within each block. Validate on all 512 eval rows.
- **Primary diagnostic** is signed wall-time savings for graph versus static,
  computed within each block as `100 × (1 − graph_ms / static_ms)`. Inspect
  all four values, the median, mean and win count. Graph versus native
  measures the combined change. Keep negative savings.
- The synchronized wall window covers steps 5–20 including data selection,
  copies, gradient clipping, optimizer updates and resets. Preinitialized
  CUDA events split input plus forward/backward from clip plus step and
  reset. Their stream intervals may include dispatch stalls. Capture cost
  and peak allocated bytes during the measured window are separate fields.
  Setup, warmup, probes and evaluation stay outside timing. A full
  time-to-target comparison would have to include setup and remeasure the
  AdamW reference. Do not project these windows onto the 89.43% goal.
- The two event intervals per update share a boundary on a single stream.
  Across all 16 updates their sum may exceed the synchronized wall window
  by at most the larger of 0.1 ms and 0.1% of that window. This one-sided
  allowance covers clock and rounding differences. Host gaps may make the
  wall window longer. This rule never adds overlapping profiler intervals.
  The earlier profile had 4.87–5.08 s of events over steps 5–20 but timed
  wall work over steps 1–20. It gives a scale for the tolerance. Clock
  drift remains uncalibrated until we have same-window measurements.

### Screening a follow-up

Use the unrounded values. Consider a full study if at least three blocks
favor replay, median signed savings against static reach 5%, and median
savings against native are positive. For each block, divide capture time by
the positive per-update difference between static and graph. A nonpositive
difference has no break-even point. Compare those estimates with the 516
updates after warmup in the historical 520-update trajectory. Treat this
as a planning check only. The four blocks repeat seed 42. A scored study
requires its own paired baseline, full setup costs and observed CE crossings.

## Local CPU check

[Download the CPU results ZIP](../../docs/evidence/MiniMind-115M-Graph-CPU.zip) ·
[23 December 2026](results/graph-115m-cpu-20261223.json) ·
[26 December 2026](results/graph-115m-cpu.json)

The ZIP contains two dated `graph.json` files and `SHA256SUMS`. Each
summary matches the corresponding JSON linked above byte for byte.
After extraction, run `sha256sum -c SHA256SUMS` in the extracted directory
and open either JSON in the [interactive report](../../docs/MiniMind-115M-Graph.html).
The first snapshot includes the 12 numerical probe measurements and
microbatch counts. The repeat retains its published aggregates. The
public archive omits worker receipts, local Git identifiers, patches
and logs. The replay command below requires the original run directory.

The three eager processes on the 4 × 32 fixture agreed within each run.
Validation CE was 7.765384 on 23 December and 7.765388 on 26 December.
Across 12 probes per run the largest absolute CE difference and relative
gradient error were both zero. Final weight hashes matched within each
run and differed between runs. The verifier requires equality within a run.

At full 16 × 512 width, the static and native paths had identical weighted
CE (8.9131345749) and identical pre-clip gradients for all 115,533,888
parameters. The four microbatches had 844, 824, 927 and 902 valid targets.
This check exercises the CPU math backend only. In the GPU arm the worker
also checks address stability for staged inputs, weights, RoPE and gradients
outside the timed loop. CUDA capture and BF16 replay await hardware testing.

## Run and verify

Use [the pinned environment](README.md#reproduce). Choose a new output
directory each time. The CPU path runs three real eager arms on the 15-layer
model and the deterministic fixture at 4 × 32, one warmup and two further
updates. It emits no CUDA measurements or speedup.

~~~bash
python prepare_data.py --fixture --output /tmp/mm-fixture
MINIMIND_TEST_CACHE=/tmp/mm-fixture python -m unittest discover -s tests -p test_speedrun_graph.py -v
python run.py --stage cpu-graph-115m --cache /tmp/mm-fixture --output /tmp/mm-graph-cpu
python -S speedrun_graph.py /tmp/mm-graph-cpu --stage cpu-graph-115m
python speedrun_parity.py --include-static --cache /tmp/mm-fixture
~~~

The optional last command checks full 16 × 512 synthetic data, including
internal masked IDs, uneven target counts and EOS at the last position.
It reuses the existing CPU activation checkpointing path. Static eager must
preserve gradient storage, match every native pre-clip gradient exactly and
keep weighted CE within 0.000001 nats. This is an FP32 math-SDPA check.

On an existing RTX 4090 with the official verified cache, use the GPU
stage. The manual workflow also exposes `graph-115m` behind its existing
first-attempt, main-branch, paid-confirmation, allowance and cleanup checks.

~~~bash
python run.py --stage graph-115m --cache /tmp/mm-official --output /tmp/mm-graph
python -S speedrun_graph.py /tmp/mm-graph --stage graph-115m
~~~

Both the controller and the default offline GPU verification require exactly
18 files under the results directory (manifest, summary and 16 cell receipts).
Standalone GPU runs copy the pinned input manifest into that directory.
The controller verifies checksums, revision, source hashes, pinned data and order,
hardware identity, complete timings, replay counts and numerical gates. It
rebuilds `graph.json` from the individual `run.json` records. For offline
replay use the original revision and the downloaded `results` directory.
Keep raw worker and hardware receipts private.

For older standalone GPU outputs without a manifest, use
`python -S speedrun_graph.py /tmp/mm-graph --stage graph-115m --cells-only`.
This checks all 16 cell records, ignores any summary, and always reports
`verification=cells_only`, `cuda_graph_verified=false` and no speed estimates.
If a manifest is present it must still match the frozen input digest.
The controller never uses this option. CPU verification remains unscored.

If the worker reports a failure during the GPU diagnostic, the controller
records the first missing cell and an allowlisted hint in
`graph-failure.json` when available. The hint is a partial diagnosis from
the worker error tail. Raw worker messages stay on the Pod. A timeout or
loss of the result connection can leave no hint. A failure cannot produce
an accepted result or trigger another allocation.
