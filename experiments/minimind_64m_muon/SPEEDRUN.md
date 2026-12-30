# MiniMind Speedrun — Chasing 89.43% on a Consumer GPU

How fast can a single consumer GPU train MiniMind-3 Dense from random weights
to **4.313321170980407 nats per valid target**? The [OpenAI NanoGPT
evaluation](https://deploymentsafety.openai.com/gpt-6-3-astra/capabilities-on-tracked-categories)
in §2.1.3.1.3 of the GPT-6.3 Astra system card inspired the 89.43% goal.
That evaluation used one H100 per trial. This experiment has its own model,
data, baseline, target and four paired seeds. Its score belongs to MiniMind.

[Round 2 · Muon with CUDA Graphs](GRAPH_SPEEDRUN.md) measures time to the same validation CE against fresh AdamW and eager Muon controls.

## Round 1 · completed repeat, Run 02

[Interactive report](../../docs/MiniMind-Speedrun-115M-Run02.html) · [16 first crossings](results/speedrun-115m-50589440801.csv) · [RTX 4090 run 50589440801](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/50589440801)

The repeat at `c30b430a58defa4808b1311f6ae6831025e64438` returned
all 42 experiment files. The preregistered comparison of grouped Muon
against fixed AdamW saved **47.89%** of training time on average,
41.54 percentage points short of 89.43%. All four pairs cleared the
previous validation bound. Including evaluations gave 48.30% mean savings.

| Layout and optimizer | First observed update | Median training time | Paired mean savings vs fixed AdamW |
| --- | ---: | ---: | ---: |
| Fixed AdamW | 1,000–1,040 | 307.23 s | baseline |
| Fixed Muon | 520 | 157.48 s | 48.89% |
| Grouped AdamW | 1,000–1,040 | 306.21 s | 0.89% |
| Grouped Muon | 520 | 160.17 s | 47.89% |

The table retains signed savings. Grouping reduced input positions by
46.12% over 1,200 updates, preserving all 17,450,208 valid targets per
configuration across seeds. With Muon held fixed, three of four pairs
took longer to reach the target after grouping (mean increase 1.99%).
With both arms grouped, Muon saved 47.42% against grouped AdamW.

The historical 40.21% describes a different run. Median fixed AdamW and
Muon times there were 119.99 s and 71.31 s respectively. Both increased
on the repeat, with a larger relative increase for AdamW. The two runs
had identical crossing steps per seed. The change in relative savings
does not establish a speedup from grouping or identify a hardware cause.

The offline report embeds all 984 validation observations. Run
`python -S -m unittest discover -s tests -p test_research_reports.py`
from the repository root to check the curves and CSV. For a full replay
of the original Actions archive, check its SHA-256 against the report,
then use the recorded source revision and the replay command below.

## Next experiment · CUDA Graph replay

[Run 02 timing diagnosis](../../docs/MiniMind-115M-Run02-Diagnosis.html) ·
[Interactive profile and experiment guide](../../docs/MiniMind-115M-Graph.html) ·
[Protocol, controls and replay commands](GRAPH.md)

On the [RTX 4090 profile](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/51050174136),
grouping removed 46.52% of input positions over 20 updates. The Muon
CUDA event windows on updates 5–20 shortened by only 0.27%. Test native
execution, a dense path with the RoPE check hoisted, static buffers and
forward/backward graph replay. Compare whole updates on fixed Muon.
This diagnostic cannot change the time-to-target score.

## Profile · where does one update spend its time?

Use fixed Muon as the reference for investigating length grouping. Include
both AdamW layouts to see whether the pattern depends on the optimizer.
Each of the four cells starts in a fresh process with seed 42. Run the normal
short check first, then trace **one extra update** on the next 16 documents.
The GPU trace covers update 21. The CPU fixture uses four rows on update 3.
The trace is outside the recorded losses, final weights, peak memory and
smoke timers. The result stays `unscored` and cannot enter a confirmation.

~~~bash
# After preparing the corresponding cache, choose a new output directory.
python run.py --stage cpu-profile-115m --cache /tmp/mm-fixture --output /tmp/mm-profile-cpu
python -S speedrun.py /tmp/mm-profile-cpu --stage cpu-profile-115m
# On one existing CUDA GPU with the verified official cache and CUPTI
python run.py --stage profile-115m --cache /tmp/mm-official --output /tmp/mm-profile
python -S speedrun.py /tmp/mm-profile --stage profile-115m
~~~

The manual RTX 4090 workflow also offers `profile-115m` with its usual
preflight, explicit paid confirmation, budget and cleanup controls.
The controller expects 14 files, including one compact `timeline.json`
per cell. It verifies the original paired checks and the extra batch's
document order digest, target count, per-layout positions and trace digest
before accepting the recomputed `speedrun.json`. The raw Kineto trace lives
in a temporary directory on the worker. The sidecars contain only relative
intervals and batch metadata. Keep the original worker receipts private.

Read `profile.cells` in the summary. Durations are in nanoseconds.

| Measurement | Interpretation |
| --- | --- |
| `host_phase_ns` | Host wall spans for input selection, accumulation (including tensor upload), clipping, optimizer steps with gradient reset, and the final synchronization. AdamW handles the auxiliary parameters in the Muon cells. |
| `cuda.counts`, `cuda.union_ns` | Recorded kernel, host-to-device (H2D) copy, other copy and memset events, plus host runtime launch, copy and synchronization calls. Each category uses its own interval union. |
| `cuda.active_ns`, `cuda.uncovered_ns` | Union across device streams and its complement inside the step. Overlapping copies and kernels count once. Host spans and device times overlap too. |
| `cuda.interior_gap_ns`, `cuda.largest_interior_gap_ns` | Total and largest gaps between visible device activities, excluding the leading and trailing edges. |
| `cuda.uncovered_during_host_phase_ns` | Uncovered time coinciding with each host phase. Kernels may outlive the host scope that launched them. |
| `cuda.uncovered_during_runtime_ns` | Time inside each runtime API category when the trace shows no active kernel, copy or memset. |

A missing kernel, H2D or runtime launch record fails CUDA acceptance.
CPU records have `cuda: null`. One profiled update can expose expensive
copies or gaps, but profiler overhead and asynchronous scheduling limit
attribution. Check gaps against launch and synchronization intervals before
testing graph replay. Confirm any speedup separately on uninstrumented runs.

## Round 1 · first attempt, no score

[Interactive W1 report in Chinese](https://jasonjiang8866.github.io/peft-fine-tuning-recipes-classification/MiniMind-FA2-W1.html) · [Offline HTML](../../docs/MiniMind-FA2-W1.html)

The full RTX 4090 attempt at commit `3931c68db4d554de42bb8116254e62681c1f607a`
hit its work deadline. The last counter reported **15 of 20** trajectory
files on the worker. The downloaded archive held **0 of 42** required experiment
files. None of the five comparisons can be scored. The historical 40.21%
below describes the earlier fixed-layout study. This attempt gives no
evidence for or against the 89.43% goal.

### What survived

The only three receipts covered preflight, allocation and cleanup.
Two successive inventory reads confirmed absence. The elapsed allocation
was 84 min 45 s, including cleanup, within the 90-minute allowance.
This [redacted record](results/speedrun-115m-progress.json) contains relative
milliseconds since allocation, phase names, progress counters and the
administrative checks needed to review the timeline.

| Observation | Time since allocation |
| --- | ---: |
| First full-stage poll, counter 0 | 5 min 20 s |
| Counter 4, end of the four scheduled smoke slots | 6 min 31 s |
| Counter 15, 11 further markers in the confirmation phase | 82 min 14 s |
| Work timeout | 84 min 36 s |
| Absence confirmed twice | 84 min 45 s |

At the tested revision the worker counted local `run.json` files. It sent
measurements to the controller only after the complete stage succeeded. The archive lacked 20 pairs of
`run.json` and `eval.jsonl`, the official manifest and `speedrun.json`.
A count cannot establish a loss, time to target, completed validation or
a right-censored observation. The score is **unavailable**. It must never
be entered as zero or estimated from the polling intervals.

### Why the window was too short

Of 90 minutes, 5 were reserved for cleanup. The controller stops starting new
polls 30 seconds before the work deadline. After the fourth marker, the 16
confirmation slots needed to average at most **292.44 seconds** to fit.
The 11 observed intervals ranged from **370.37 to 454.42 seconds** with a
**427.04-second median**. They include process startup, training, evaluation
and polling jitter. They cannot rank the optimizers or layouts.

At the fastest observed interval for every slot, startup and execution
would take 105.28 minutes. At the median they would take 120.39 minutes.
Both scenarios exclude cleanup and are for capacity planning only. The
log does not establish why individual trajectories took this long.

### Reproduce the audit

From this directory, `python -S speedrun_timeout.py` rebuilds the timeline
and lists all 42 missing files using the frozen schedule. Run
`python -S -m unittest discover -s tests -p 'test_speedrun_timeout.py'`
to check missing or reordered markers, extra fields, cleanup and the
absence of a score. No GPU or third-party package is required.

[PR #40](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/pull/40)
subsequently added incremental transfer and digest checks. A timeout can now
leave diagnostic traces on the controller. It cannot recover the first
attempt. Full scoring still requires all 42 files. The completed repeat
kept the target, schedule, split and seeds fixed.

## Starting point

[Run 50316997635](DENSE115M.md#115m-result) on an RTX 4090 supplies the
independent AdamW reference target and the two screened learning rates.
Run `python -S speedrun_baseline.py` to check the frozen choices and reconstruct
all eight first crossings from the [published curves](../../docs/MiniMind-115M-4090.html)
and [CSV](results/115m-50316997635.csv).

| Seed | AdamW time | Muon time | 10.57% of AdamW time |
| --- | ---: | ---: | ---: |
| 789 | 116.24 s | 71.31 s | 12.29 s |
| 1011 | 121.04 s | 71.30 s | 12.79 s |
| 1213 | 121.07 s | 71.32 s | 12.80 s |
| 1415 | 118.93 s | 71.39 s | 12.57 s |

Muon averaged **40.21%** saved. The original study's paired median was
**40.54%**. Each Muon run first reached the target at update 520. With a
uniform acceleration and unchanged trajectories, matching the goal would
take another **5.66×** speedup. At 520 updates the equivalent constant
cost is **24.25 ms/update**, including optimizer setup amortized through
the crossing. The last scheduled evaluation inside each illustrative budget
was update 80, with median CE 6.55075. These budgets describe the gap.

## Round 1 · How much does right padding cost?

Through the historical Muon crossings, 44.45% of the 16 × 511 shifted label
slots per update carried a target on average. The remaining fraction cannot
be read as a time saving. Each microbatch still has to accommodate its longest
document, and optimizer work depends on parameter count.

| Cell | Matrix optimizer | How inputs are handled |
| --- | --- | --- |
| fixed-adamw | AdamW at 0.000125 | Original 512 positions. Primary baseline. |
| fixed-muon | Muon at 0.01 | Original 512 positions. Current recipe. |
| grouped-adamw | AdamW at 0.000125 | Group similar lengths within an update and trim trailing padding. |
| grouped-muon | Muon at 0.01 | Same grouping and trimming. Primary candidate. |

Each update starts with exactly the same 16 documents in all four cells.
The grouped layout sorts those 16 rows stably by the last nonzero token,
then takes four groups of four. It rounds each group's longest span up to
eight positions. Documents stay separate. Every valid shifted label, including
EOS, keeps its original prefix and position. Each microbatch contributes its
mean CE times its fraction of the update's valid labels. Clip once and take
one optimizer step. The changed reduction order and BF16 kernels may change
the numerical trajectory. Validation always uses the original padded layout.

All four cells use the same 115,533,888 parameters, FP32 weights, BF16
autocast, Flash SDPA, tied embedding and auxiliary AdamW at 0.0005. The
[plan](configs/speedrun.json) pins the [15-layer protocol](DENSE115M.md)
and stops each confirmation at update 1,200. This covers the historical
latest crossing at 1,040 with eight more evaluation intervals. The original
40-update warmup and 1,600-update cosine schedule are unchanged.

The full stage starts with four unscored 20-update checks on seed 42.
For each optimizer the final CE difference between layouts must be at most
0.05 nats. CUDA events on updates 5–20 separate input plus forward/backward
from clipping plus the optimizer. These stream intervals include dispatch
gaps. Confirmation uses fresh processes without those events. A balanced
order rotates the four cells through every position across seeds 789, 1011,
1213 and 1415. These are repeat measurements on the same seeds and split.
The full stage totals 20 trajectories, 19,280 updates and 984 evaluations.

## Score and interpretation

The primary comparison uses **grouped Muon versus fixed AdamW remeasured
on the same GPU**. The two within-optimizer comparisons isolate the layout
change. Comparing optimizers on both layouts reveals how much of the gain
survives a faster baseline. Keep all five comparisons.

- Start the synchronized training clock before optimizer creation. Include
  data delivery, grouping, all updates and first-use overhead. Pause for
  validation. The second clock includes scheduled validation.
- Take the first scheduled CE at or below the frozen target on 512 evaluation
  documents, every 20 updates. Keep the previous time as the lower bound.
  A resolved win requires the candidate to beat that lower bound.
- Average `100 × max(0, 1 − candidate_seconds / baseline_seconds)` across
  the four paired seeds. Also report signed mean and median savings and
  the signed wall-clock mean, so regressions stay visible.
- A missed target is right-censored. Withhold the affected comparison and
  mark the round incomplete. Never extrapolate or score a CPU or smoke run.
  The goal requires a complete round and an unrounded primary score ≥ 89.43%.

## Reproduce and verify

Use [the pinned dependencies and cache preparation](README.md#reproduce).
Run in this directory with new output paths.

~~~bash
python -S speedrun_baseline.py
OMP_NUM_THREADS=2 python speedrun_parity.py --cache /tmp/mm-fixture
OMP_NUM_THREADS=2 python run.py --stage cpu-speedrun-115m --cache /tmp/mm-fixture --output /tmp/mm-cpu-race
# On one existing native-BF16 GPU with the verified official cache
python run.py --stage speedrun-115m --cache /tmp/mm-official --output /tmp/mm-race
python -S speedrun.py /tmp/mm-race --stage speedrun-115m
~~~

The parity check uses a synthetic batch of 16 padded to 512, with internal
masked IDs. It recomputes layer activations on CPU to bound memory. It checks
the weighted CE and all pre-clip gradients. The short CPU run uses 32-token
inputs and requires the two layouts to agree within 0.0001 nats after two
updates. Neither CPU check estimates CUDA speed.

The manual [RTX 4090 workflow](../../.github/workflows/minimind-runpod.yml)
accepts `speedrun-115m` or the optional standalone `speedrun-smoke-115m`.
The full stage already includes the four checks. With paid confirmation
off the workflow performs a read-only placement and budget check. A paid
run requires the default branch and an explicit allowance including cleanup.

Inspect `results/speedrun.json`, each cell's `run.json` and `eval.jsonl`.
The controller verifies 42 files for a full run, including the official data
manifest, and recomputes the report. Replay with the run's source revision
and the downloaded `results` directory. A passing workflow indicates valid
evidence. Read the report's status to determine the outcome.

During a full run, each completed trajectory is copied to the controller
as soon as its metadata has been published atomically. Polls request only
unacknowledged trajectories in the frozen order. A lost response leaves the
offset unchanged. On failure or timeout, inspect `partial/unscored.json`
and the checksummed traces already copied into `partial/`. They can identify
slow phases and individual crossings. They do not earn a challenge score.
The controller accepts a complete run only after the 42-file replay and
comparison against every previously received digest. Cleanup and the time
and dollar limits still apply on every exit.
