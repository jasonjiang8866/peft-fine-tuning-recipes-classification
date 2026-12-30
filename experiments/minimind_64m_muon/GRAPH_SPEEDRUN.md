# MiniMind 115M Speedrun · Muon with CUDA Graphs

How much training time does Muon with a captured forward and backward pass
save against AdamW at **4.313321170980407 nats per valid target**? Compare
it with ordinary Muon as well. The [short diagnostic](GRAPH.md) timed updates
5–20 after capture. This round measures the full path to a scheduled hit.

## Fixed comparisons

| Code | Optimizer and training path | Role |
| --- | --- | --- |
| A | Fixed-width AdamW, native eager | Primary baseline |
| M | Fixed-width Muon, native eager | Optimizer control |
| G | Fixed-width Muon, static inputs and CUDA Graph replay | Primary candidate |

The challenge score uses **G versus A**. Report **M versus A** and **G versus M**
on the same GPU. G versus M includes the specialized dense forward, persistent
buffers, gradient clearing and graph replay together. The earlier diagnostic
isolates individual changes. There is no graph AdamW arm in this round.

All arms train the same 115,533,888 parameters from random initialization.
Reuse the [frozen rates and target](configs/speedrun.json), 40-update LR
warmup and 1,600-update cosine horizon. Run **all 1,200 updates** even after
a hit. Each update has four microbatches of four 512-position rows. Keep the
original valid-label weighting, BF16 autocast, FP32 weights, Flash SDPA, tied
embedding, auxiliary AdamW and one gradient clip per update. Each trajectory
starts in a fresh process. Every scheduled evaluation uses the original
MiniMind forward on the same 512 held-out documents.

| Seed | Order | Updates per arm | Purpose |
| ---: | --- | ---: | --- |
| 42 | A M G | 20 | Unscored numerical and execution checks |
| 789 | A M G | 1,200 | Confirmation |
| 1011 | M G A | 1,200 | Confirmation |
| 1213 | G A M | 1,200 | Confirmation |
| 1415 | G M A | 1,200 | Confirmation |

The first three confirmation blocks rotate positions. The fourth reverses the
first, so each position occurs once or twice per arm. Reusing the earlier
seeds and split makes this a paired repeat. The [schedule](configs/graph_race.json)
pins document order and validation-interval token counts from
[Run 02](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/50589440801).
Only workload identities carry over. Each time and loss comes from the new run.

## Clocks and acceptance

- After initialization and the step-zero check, synchronize and start both
  clocks before creating the stream, static buffers or optimizers. Include
  input staging, four real warmup updates, capture and first replay. Keep
  clipping, learning rates, optimizer steps and gradient clearing outside
  the graph and inside the clocks. Pause the training clock for scheduled
  evaluation. The wall clock includes every evaluation after step zero
  through the first observed hit. Setup of the Pod and data cache counts
  toward the allocation budget separately.
- Capture once before update 5. Check stable addresses across evaluations.
  Confirm the exact cumulative training replay count at every checkpoint,
  ending at 16 for smoke and 1,196 per scored G arm. During smoke only,
  compare A/B/A batches against native gradients at the same weights and
  recheck the first batch after training. Exclude these four probe replays
  from update counts. Apply the [diagnostic tolerances](configs/graph.json)
  and require absolute M versus G validation CE drift of at most 0.05 at
  update 20. Abort before confirmation on failure.
- Keep all 738 scheduled observations, including step zero in 15 trajectories
  totaling 14,460 updates. The first CE at or below target every 20 steps
  supplies the observed time. Report the previous evaluation bound and
  count a resolved win only if the candidate beats that bound.
- Follow [the original scoring rule](SPEEDRUN.md#score-and-interpretation).
  Average the four paired savings percentages after flooring each at zero.
  Also show signed mean, signed median and signed mean wall-clock savings.
  Right-censored pairs withhold their comparison. All three comparisons
  must be complete and the unrounded primary score must reach **89.43%**
  for the challenge to pass. Partial transfers never score.

## Replay

Use the [pinned runtime and prepared data](README.md#reproduce). Run in this
directory with fresh output directories. The CPU rehearsal uses 32 positions,
two updates and a static Muon proxy. It cannot measure CUDA performance.

~~~bash
OMP_NUM_THREADS=2 python run.py --stage cpu-speedrun-graph-115m --cache /tmp/mm-fixture --output /tmp/mm-gcpu
python -S graph_race.py /tmp/mm-gcpu --stage cpu-speedrun-graph-115m --revision "$(git rev-parse HEAD)"

# On one existing RTX 4090 with the official cache
python run.py --stage speedrun-graph-115m --cache /tmp/mm-official --output /tmp/mm-grace
python -S graph_race.py /tmp/mm-grace --stage speedrun-graph-115m --revision "$(git rev-parse HEAD)"
~~~

For a downloaded Actions archive, check out the run's exact commit and use
its extracted `results` directory. The verifier requires 32 files, including
the manifest and the independently reconstructed summary. The manual GPU
workflow defaults to read-only preflight. The [shared budget guard](../../runpod/README.md)
requires full-duration headroom and agreement between REST and GraphQL.
It blocks disputed snapshots before allocation. The controller reserves time
and cost for cleanup and accepts completed trajectories incrementally. A paid dispatch requests one
GPU once. No automatic restart or new allocation follows a timeout.
