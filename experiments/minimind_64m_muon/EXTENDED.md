# MiniMind-3 64M · Longer training with a wider learning-rate search

Does the time saving survive a wider, equal-budget search on both sides and a later loss target? This follow-up trains the same 63,912,192-parameter model from scratch. It keeps the corpus, held-out documents, model, optimizer assignments, auxiliary LR, batch, sequence length, precision and attention backend in the [first study](PLAN.md). Each pair uses the same physical GPU, initialization and sample order.

## First study

[Run 48928321569](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/48928321569) on [3175e2a](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/commit/3175e2a86722f885e2aebf6cdcbca82968033150) used one RTX 4090 and 800 updates per confirmation. The independent AdamW reference at update 400 set the target to 5.378384489898335 nats per valid token.

| Seed | AdamW seconds (updates) | Muon seconds (updates) | Paired saving |
| --- | ---: | ---: | ---: |
| 42 | 43.20 (400) | 28.38 (200) | 34.30% |
| 123 | 47.99 (400) | 28.45 (200) | 40.72% |
| 456 | 52.52 (420) | 28.65 (200) | 45.44% |

The median paired saving was 40.72% for training and 43.53% through validation. The winning matrix LRs were the smallest AdamW rate and the largest Muon rate in the first grid. This motivates a fresh comparison. The first run used Transformers 5.6.1. [PR #28](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/pull/28) updated the common dependency to 5.10.1. Compare optimizers within each study and treat differences between studies as descriptive. The original [artifact](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/48928321569/artifacts/16597423744) has SHA-256 `ed97772272dc6fb4550e7f03fbdc95da198d436f44421e50fca84d3a6f298c9a`.

## Extended 64M result

On one RTX 4090, Muon reached **4.264990 nats per valid token** sooner in all four pairs.
The median paired training time saving was **46.84%**. Including validation it was
**47.01%**. At the frozen training time of 234.304 seconds the median paired CE
difference (Muon minus AdamW) was −0.7661. All four crossing intervals were
disjoint. The predeclared decision was `scale_up`.

| Seed | AdamW seconds (updates) | Muon seconds (updates) | Paired saving |
| --- | ---: | ---: | ---: |
| 789 | 227.67 (1,000) | 121.57 (540) | 46.60% |
| 1011 | 242.33 (1,040) | 129.84 (560) | 46.42% |
| 1213 | 245.15 (1,060) | 128.92 (560) | 47.41% |
| 1415 | 243.23 (1,060) | 128.74 (560) | 47.07% |

The winners were AdamW `0.000125` and Muon `0.01`, both inside their grids.
The median paired reduction in updates was 46.66%. Over the full 1,600 updates,
the median paired change in time per update was +0.05% for Muon.
The gain came primarily from reaching the target in fewer updates.

| Target source | Validation CE | AdamW reached | Muon reached | Training time saved |
| --- | ---: | ---: | ---: | ---: |
| Original study | 5.378384 | 4/4 | 4/4 | 50.62% |
| Reference at 400 | 5.318094 | 4/4 | 4/4 | 48.19% |
| Reference at 1,000 (primary) | 4.264990 | 4/4 | 4/4 | 46.84% |
| Reference at 1,400 | 4.082009 | 1/4 | 4/4 | Withheld |

At the last target three AdamW traces were right-censored at 1,600 updates.
All four pairs share the same validation documents. The two studies used
different hosts and training schedules, so compare optimizers within each study.

[Per-arm measurements](results/64m-49336913046.csv) ·
[Run 49336913046](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/49336913046) ·
[Source 86a6712](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/commit/86a671218567c596c2e52bacf428ddb17bfe1095) ·
[Post-cleanup inventory check](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/49359129596)

The [original archive](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/49336913046/artifacts/16792629515)
has SHA-256 `2175616084c3f352decb8ab38959d3cf5d82a45d387d219cbd97ca14283a64fa`.
The CSV preserves its `paired.csv` fields with LF line endings.

## Fixed design for the extended study

Use the [extended settings](configs/extended.json) over the [base settings](configs/protocol.json). Run all 21 trajectories serially on one RTX 4090 in fresh processes, for 18,440 updates total.

| Phase | Seed | Design |
| --- | --- | --- |
| Smoke | 42 | 20 updates per arm with a matching step-zero CE and token counts. Exclude from estimates. |
| LR selection | 23 | 400 updates per candidate. Use the prefix of the new 1,600-update cosine schedule, including the shared 40-update warmup. |
| Reference | 29 | Independent AdamW run of 1,600 updates. Freeze validation CE and training time at update **1,000** before the first confirmation. |
| Confirmation | 789, 1011, 1213, 1415 | 1,600 updates per arm and seed. Run AdamW first on seeds 789 and 1213, Muon first on 1011 and 1415. No early stopping. |

- AdamW matrix LRs are 0.0000625, 0.000125, 0.00025, 0.0005 and 0.001.
- Muon matrix LRs are 0.005, 0.01, 0.02, 0.03 and 0.04.
- The shared embedding/output and RMSNorm parameters use AdamW with peak LR 0.0005 in both arms. The 56 attention and MLP matrices receive the selected optimizer.
- Minimize tuning CE at update 400 separately for each arm. Prefer the smaller LR in an exact tie. Report a winner on the boundary. Never widen the grid after viewing confirmation outcomes.

## Interpretation

Use the first scheduled validation at or below each target, every 20 updates. Start timing before optimizer construction. The primary timer includes training and input delivery and pauses during validation. Also report the time through the end of validation. For each pair calculate 100 × (1 − Muon seconds / AdamW seconds). Take the median of all four paired percentages. Report a missing crossing as right-censored and withhold the aggregate for that target. Keep the previous evaluation time so that overlapping crossing intervals remain visible.

The decision uses **only** the new update-1,000 target. Require four resolved wins, median training savings of at least 15% and a nonpositive median paired CE difference at the frozen common training time. Only this equal-time check uses interpolation, within observed brackets. A missing primary crossing or equal-time measurement makes the decision incomplete. Keep the original decision rules for small, mixed or unresolved effects.

Secondary comparisons report the reference CEs at updates 400 and 1,400 and the exact target from the first study. These comparisons do not replace the primary endpoint. The new cosine horizon, selected rates and seeds can all affect the result. The same numeric target permits a comparison of recipes across studies, without isolating any single cause. The four pairs use the same held-out documents, so the experiment measures seed variation on this corpus.

## Replay

Prepare the data using the [shared instructions](README.md). The unchanged cache manifest identifies the base protocol. Each extended trace fingerprints the entire effective training protocol as sorted, compact JSON. The frozen file records that configuration, all ten screen hashes, the selected rates, the reference hash and all four thresholds. The original study still uses its raw protocol file hash.

~~~bash
python run.py --stage extended --cache /tmp/mm-official --output /tmp/mm-extended
python report.py /tmp/mm-extended --protocol extended
~~~

For a downloaded Actions archive, use its extracted `results/` directory as the report input. Rebuild on a copy to keep the original checksums intact. The controller expects 48 files including 21 pairs of metadata and evaluation logs, a manifest, a smoke result, a frozen protocol, JSON and CSV summaries and a plot. A valid result can favor either optimizer.
