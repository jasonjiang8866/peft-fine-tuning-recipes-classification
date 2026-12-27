# MiniMind-3 Dense at 15 layers

Does the [64M result](EXTENDED.md#extended-64m-result) survive a depth increase?
The primary comparison is **Muon vs AdamW within the 15-layer model**.
This is a custom 115M-class configuration of the
[pinned MiniMind-3 implementation](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/model/model_minimind.py).
Both arms train from random initialization. No pretrained weights are used.

## 115M result

**Muon reached 4.313321 nats per valid token first on all four seeds.**
The median paired training time saving was **40.54%** and the saving including
validation was **43.36%**. The independent AdamW reference set the common
training budget at 116.314 seconds. The median paired CE difference at that
time was −0.6789 (Muon minus AdamW). All four crossing intervals were disjoint,
meeting the preregistered `scale_up` criteria.

| Seed | AdamW seconds (updates) | Muon seconds (updates) | Training time saved |
| --- | ---: | ---: | ---: |
| 789 | 116.24 (1,000) | 71.31 (520) | 38.65% |
| 1011 | 121.04 (1,040) | 71.30 (520) | 41.09% |
| 1213 | 121.07 (1,040) | 71.32 (520) | 41.10% |
| 1415 | 118.93 (1,020) | 71.39 (520) | 39.98% |

Both selected matrix learning rates were inside the search grids, 0.000125
for AdamW and 0.01 for Muon. Over 1,600 updates the median time per update
was 116.38 ms for AdamW and 137.00 ms for Muon, a 17.72% increase. The
median paired reduction in updates to the target was 49.51%.

| Target source | CE | AdamW reached | Muon reached | Training time saved |
| --- | ---: | ---: | ---: | ---: |
| Reference at 400 | 5.497554 | 4/4 | 4/4 | 43.84% |
| Reference at 1,000 (primary) | 4.313321 | 4/4 | 4/4 | 40.54% |
| Extended 64M primary | 4.264990 | 4/4 | 4/4 | 41.65% |
| Reference at 1,400 | 4.093522 | 2/4 | 4/4 | Withheld |

AdamW seeds 1011 and 1213 were right-censored at the last target.
The 64M and 115M studies used the same tokenized inputs and seed permutations
on different RTX 4090 hosts. Even at the shared target, the 5.19 percentage
point gap between the two savings estimates cannot be attributed to depth alone.

[Interactive results](https://jasonjiang8866.github.io/peft-fine-tuning-recipes-classification/MiniMind-115M-4090.html) ·
[Per-arm CSV](results/115m-50316997635.csv) ·
[Run 50316997635](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/50316997635) ·
[Source 7798aac](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/commit/7798aac6b49b851f5f101931058c94ebe742e812) ·
[Independent inventory check](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/50329329476)

The [original artifact](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/50316997635/artifacts/17241455936)
has SHA-256 `4b234597e325fb171b84c3af292e967defd23bb310af6e84224f3a6414e17b47`.
The CSV preserves its `paired.csv` fields with LF line endings. The report
embeds the confirmation curves so they remain viewable after artifact expiry.

## Controlled change

| | 64M extended | 115M Dense |
| --- | ---: | ---: |
| Transformer blocks | 8 | 15 |
| Unique trainable parameters | 63,912,192 | 115,533,888 |
| Attention and MLP projection weights | 56 | 105 |
| Elements in those matrices | 58,982,400 | 110,592,000 |
| Shared embedding/output and RMSNorm elements | 4,929,792 | 4,941,888 |

Both models have width 768, 8 attention heads, 4 KV heads, head dimension 96,
MLP width 2,432 and a 6,400-token vocabulary. Check every named parameter,
shape, group and element count when creating the model and replaying GPU results.
The output head and embedding share one parameter, updated once by AdamW.
All RMSNorm weights also use AdamW. The matrix group alone switches optimizer.
The [base settings](configs/protocol.json), [extended settings](configs/extended.json)
and [15-layer override](configs/dense115m.json) are applied in that order.
The data manifest stays fixed. The effective 115M protocol SHA-256 is
`b15b56a0a8911b7237f6a1b52a928e1f7800a5ae3dc26b4306587a56c2f8e7ac`.

## Frozen GPU comparison

Use one native-bf16 RTX 4090, FP32 weights, BF16 autocast, Flash SDPA, length 512,
microbatch 4, effective batch 16 and validation every 20 updates. Keep the same
seeds and input permutations as the extended study. Weights match within each
pair. The additional layers change the initial state across sizes.

| Phase | Seed | Work |
| --- | --- | --- |
| Smoke | 42 | 20 updates per arm. Check both arms before the screen. |
| LR screen | 23 | Five runs per optimizer, 400 updates each. Minimize final CE on the 512 tuning documents, breaking ties toward the lower LR. |
| Reference | 29 | Train an independent AdamW arm for 1,600 updates. Lock target CE and elapsed training time at step 1,000 before any confirmation run. |
| Confirmation | 789, 1011, 1213, 1415 | Run both arms for 1,600 updates per seed in fresh processes. AdamW runs first for 789 and 1213. Muon runs first for 1011 and 1415. |

AdamW matrix peak LRs are 0.0000625, 0.000125, 0.00025, 0.0005 and 0.001.
Muon peak LRs are 0.005, 0.01, 0.02, 0.03 and 0.04. Select both rates again.
Report any grid boundary winner. The auxiliary LR remains 0.0005 in both arms.
The screen uses the first 400 steps of the same 40-step warmup and 1,600-step
cosine schedule. A full study has 21 trajectories, 18,440 updates and
943 evaluation records including step zero.

## What counts as a win

Time starts just before optimizer construction. The primary clock includes
training and input delivery, pausing for validation. The second clock runs
through validation. Take the first scheduled observation at or below the frozen
115M reference CE. Keep the previous observation to test separation of crossing
intervals. Report a missing crossing as right-censored and withhold the
aggregate for that target. Compute the median of four paired percentages,
each measured as `100 × (1 − Muon seconds / AdamW seconds)`.

Require four resolved wins, at least 15% median training time saved and a
nonpositive median paired CE difference (Muon minus AdamW) at the frozen
common training time. Only the equal-time check permits interpolation, within
observed brackets. Apply the [same decision rules](EXTENDED.md#interpretation)
to small, uncertain or incomplete results. A resolved small or negative effect
with consistent direction returns `stop_at_115m`.

Reference steps 400 and 1,400 and the 64M extended primary CE
(`prior_study = 4.264989807875573`) are secondary targets. No 115M confirmation
measurement sets any target. Shared documents constrain generalization.
Different hosts, reselected LRs and different initial weights limit causal
claims about the effect of depth across studies.

## Run and replay

From this directory use the [pinned environment and cache setup](README.md#reproduce).
CPU checks exercise the actual model with short inputs. Only GPU traces on the
verified full corpus are eligible for the time comparison.

~~~bash
python run.py --stage cpu-check-115m --cache /tmp/mm-fixture --output /tmp/mm-115m-cpu
python run.py --stage smoke-115m --cache /tmp/mm-official --output /tmp/mm-115m-smoke
python run.py --stage dense115m --cache /tmp/mm-official --output /tmp/mm-115m-study
python report.py /tmp/mm-115m-study --protocol dense115m
~~~

The standalone smoke is optional. The full study already includes that pair.
In the manual [RunPod workflow](../../.github/workflows/minimind-runpod.yml),
select `dense115m` for the full comparison or `smoke-115m` for the short pair.
The default is read-only preflight. Set explicit time and dollar allowances
including cleanup. A confirmed dispatch allows one temporary Pod on main.
The controller reserves five minutes for cleanup and USD 1 for extras.
The actual work window also depends on the live quote.

For offline replay of the `minimind-115m-evidence` artifact, use a copy of its
`results/` directory with `python report.py COPY --protocol dense115m`.
Compare the regenerated report and CSV with the originals. Expect 48 checksummed
files for a full study, plus the controller receipts. Verify the cleanup receipt
and a fresh inventory check independently of the experiment outcome.
