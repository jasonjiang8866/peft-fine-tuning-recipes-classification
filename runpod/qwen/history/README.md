# Qwen3.5-2B paired prediction replay

At 200 steps Muon won 12 of 17 validation pairs and 11 of 17 test pairs.
The smaller average test gain is sensitive to which examples are evaluated.
For seed 58 the gap went from +2.680 points on validation to −0.555 on test.
The same test subset appeared throughout the project. Treat this as a retrospective
check and keep it out of model selection.

| Training budget | Seeds | Split | AdamW weighted F1 | Muon weighted F1 | Mean gap (pp) | Muon wins | 95% bootstrap interval (pp) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 200 steps | 42–58 | Validation | 90.778% | 91.473% | +0.696 | 12/17 | +0.030 to +1.381 |
| 200 steps | 42–58 | Test | 88.286% | 88.712% | +0.426 | 11/17 | −0.142 to +1.030 |
| 180 s snapshot | 55–58 | Validation | 90.027% | 90.683% | +0.657 | 3/4 | −0.974 to +2.192 |
| 180 s separate run | 51–54 | Validation | 90.568% | 90.709% | +0.141 | 2/4 | −1.175 to +1.521 |
| 180 s separate run | 51–54 | Test | 87.770% | 88.000% | +0.229 | 3/4 | −1.031 to +1.524 |

Gaps are Muon minus AdamW in percentage points, computed before rounding.
The 200-step summary spans five allocations with different commits and timing
instrumentation. All used the same pinned evaluation rows and learning rates.
Keep timing protocols separate. Seeds 51–54 stopped at the time target in a
separate allocation. Seeds 55–58 continued to 200 steps and only have validation
predictions at the timed snapshot. See the [original protocol](../README.md#single-trajectory-budget-comparison-on-seeds-5558).

## Which classes contributed?

Mean per-class F1 gaps across the 17 fixed-step pairs follow. Each validation
class has 256 rows. The test set has slightly different class counts.

| AG News class | Validation gap (pp) | Test rows | Test gap (pp) |
| --- | ---: | ---: | ---: |
| World | +0.763 | 273 | +0.347 |
| Sports | +0.571 | 251 | +0.023 |
| Business | +0.802 | 251 | +0.300 |
| Sci/Tech | +0.646 | 249 | +1.045 |

## Which examples changed across seeds?

Across 17 seeds the 451 corrections and 376 regressions represent 258 distinct
test examples. Business recall fell even as its F1 rose because false positives
fell from 665 to 587. See the [per-example analysis](ERROR_STABILITY.md)
for error frequencies, paired uncertainty and the offline row explorer.

## Reproduce from the repository root

Use Python 3.12 and NumPy (the CPU workflow pins 2.2.6). This runs offline.

```sh
OPENBLAS_NUM_THREADS=2 python runpod/qwen/history_report.py > history-report.json
```

The JSON includes per-seed steps and scores, class supports, F1, the median
gap and the range after leaving out each seed. Scores are fractions and
fields ending in `_pp` use percentage points.

For each endpoint the script makes 20,000 paired bootstrap draws with a
single NumPy generator seeded at 20261215 in table order. In each draw:

1. Resample row IDs with replacement within each true class. Use the same
   multiplicities across all seeds and both optimizers on that split.
2. Resample seed pairs with replacement within each original allocation,
   retaining each allocation's seed count.
3. Recompute F1 from each resampled confusion matrix, weight by class support,
   and average the paired gaps with equal weight per sampled seed.

The bounds are the 2.5th and 97.5th percentiles. This exploratory analysis
conditions on the observed class mix and allocations. The small number of
seeds per run and repeated use of the same 1,024 rows per split limit what
we can infer about new hosts and datasets. The original validation decisions
and leave-one-out criteria remain unchanged.

## Archive format and provenance

[The frozen projection](predictions.json) has 94,208 predictions. Each digit
in a prediction string is a class ID from 0 to 3 at the corresponding position in
`examples[split].row_ids` and `labels`. Validation IDs refer to the AG News
training split and test IDs to its official test split. Only the dual run has
`timed_validation`. The archive omits input text, Pod details, logs and weights.

| Seeds | Original Actions evidence |
| --- | --- |
| 42–44 | [Baseline](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/45059026463) |
| 45–50 | [45–47](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/45293779666) and [48–50](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/45293914752) |
| 51–54 | [180 s](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/46126970962) and [200 steps](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/47671679153) |
| 55–58 | [Both endpoints](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/48358510029). Evaluation completed before weight download failed. |

If you have the six original `qwen-optimizer-evidence` ZIPs, name each
`<Actions run ID>.zip` in one directory. The [exporter](../history_archive.py)
checks the original SHA-256 digests, uses the existing batch verifier, then
checks the reduced file digest. The ZIPs are optional for statistical replay.

```sh
python -S runpod/qwen/history_archive.py /path/to/zips > regenerated.json
cmp regenerated.json runpod/qwen/history/predictions.json
```
