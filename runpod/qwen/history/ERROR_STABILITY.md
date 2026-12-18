# Cross-seed error stability on AG News

**Muon was more consistent across the observed seeds.** For a test example and
two distinct seeds, correctness differed 5.971% of the time for Muon and
6.868% for AdamW. The 95% intervals for the overall accuracy and weighted F1
gaps both include zero when resampling examples and seed pairs together.

![Test corrections and regressions by true class](stability/test_events.svg)

The [32 examples missed on every seed](stability/Qwen-200step-always-wrong.csv)
are identified by official AG News test row ID. The columns give per-arm counts
of each predicted class and the predictions in seed order. The CSV omits article text.
The [follow-up review](AG_NEWS_AUDIT.md) examines conflicting labels, topic
boundaries and possible model errors, and bounds their effect on the accuracy gap.
These results describe a previously reused test subset. They did not inform
hyperparameter selection or change the original validation criteria.

This CPU analysis reads the frozen Qwen3.5-2B predictions from
[PR #31](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/pull/31)
at [07655148213f29733729deab66797f9618045343](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/tree/07655148213f29733729deab66797f9618045343).
It can run separately from the trainer and the provider client. The only input
is [predictions.json](predictions.json). Its byte-level SHA-256 must be
`c20f20b07ebc221840f6ecf585908e2c23eef6b523c97ddf7da2df1fe2403bd5`.
Preserve LF endings. The projection and both ordered example manifests are
verified. The six source ZIPs are outside the scope of this replay.

## Run offline

Use Python 3.12 with NumPy. The historical CPU job pins 2.2.6. This replay
also passed under 2.3.5. From the repository root run

```sh
export OPENBLAS_NUM_THREADS=2
python runpod/qwen/error_stability.py --out results
python runpod/qwen/stability_charts.py --out results
python -m unittest discover -s tests -p test_qwen_error_stability.py -v
```

Open `results/Qwen-Error-Stability.html` in a browser. The figures and summary
are static and the explorer uses embedded data. All processing stays local.
Use the default 20,000 draws for the report. A smaller positive `--draws`
on the first command is intended for smoke testing only. It changes the random
stream and the intervals. The annotated report requires the full replay.
The CPU regression compares the checked-in CSV and both figures with the
regenerated outputs.

## Endpoints and identifiers

| Key | Seed pairs | Split | Predictions |
|---|---|---|---:|
| fixed_200_validation | 42–58 | validation | 34,816 |
| fixed_200_test | 42–58 | test | 34,816 |
| snapshot_180s_validation | 55–58 | timed validation | 8,192 |
| separate_180s_validation | 51–54 | validation | 8,192 |
| separate_180s_test | 51–54 | test | 8,192 |

Each endpoint uses 1,024 examples. Validation row IDs index AG News train and
test IDs index AG News test. Within an endpoint, join by row ID. Across
protocols use the split and row ID to identify the underlying example.
The same 2,048 split-specific examples account for all 5,120 endpoint rows.
A seed that appears in two protocols is not an additional independent seed.
The snapshot has validation only. The four fixed-step and snapshot pairs
for seeds 55–58 use the same trajectories. Keep them separate in all summaries.

## What the fixed-step results show

A correction means AdamW is wrong and Muon is correct on the same row and
seed. A regression means the reverse. All deltas are Muon minus AdamW.

| Test class | Rows | Corrections | Regressions | Net correct | Rows with either | Rows with both | Always wrong | Δ recall (pp) | Δ precision (pp) | Δ F1 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| World | 273 | 102 | 77 | 25 | 55 | 26 | 16 | +0.539 | +0.064 | +0.347 |
| Sports | 251 | 20 | 19 | 1 | 17 | 4 | 0 | +0.023 | +0.024 | +0.023 |
| Business | 251 | 131 | 165 | −34 | 86 | 44 | 12 | −0.797 | +1.516 | +0.300 |
| Sci/Tech | 249 | 198 | 115 | 83 | 100 | 47 | 4 | +1.961 | +0.296 | +1.045 |

On test, 451 corrections and 376 regressions yield 75 additional correct
predictions in 17,408 paired events. Exactly 207 rows see corrections and
172 see regressions. Of the 258 unique rows involved, 121 change direction
across seeds. Muon has fewer errors on 135 rows, more on 96 and the same
count on 793. The two arms are correct on every seed for 721 rows and
wrong on every seed for 32. For 29 of those 32 rows, all 34 predictions
agree on a single wrong label. Ten Business examples always map to Sci/Tech.

The mean test accuracy gap is +0.431 pp, with a joint 95% interval
[−0.144, +1.040]. The weighted F1 gap is +0.426 pp [−0.142, +1.030].
The corresponding validation gaps are +0.695 pp [+0.029, +1.379] and
+0.696 pp [+0.030, +1.381]. For Business, false negatives rise from
699 to 733 but false positives fall from 665 to 587. This explains the
opposite signs for recall and F1. The mean class F1 is calculated separately
for each seed before averaging.

![Test accuracy and F1 gaps with joint 95% intervals](stability/test_overall.svg)

With the 17 seeds held fixed and examples resampled within classes, the
correctness disagreement gap is −0.896 pp [−1.363, −0.432]. For pairs within
the same allocation, the pooled gap is −0.846 pp [−1.363, −0.326] across 21 combinations.
Four allocations show less disagreement and one is tied. This conditional
interval does not quantify uncertainty about future seeds or hosts.

## Definitions and uncertainty

- For a row with S pairs and k errors the error rate is k/S. The probability
  that two distinct observed seeds disagree on correctness is
  2k(S−k)/(S(S−1)). Both a perfect predictor and a consistently wrong one
  have zero disagreement. The independent check enumerates every seed combination.
- Among all 136 unordered test seed combinations the mean disagreement is
  6.868% for AdamW and 5.971% for Muon. Restricting to the 21 combinations
  from the same allocation gives 6.789% and 5.943%. The allocation comparison
  weights each combination equally. These combinations share seeds. Intervals
  for disagreement resample rows only and hold all observed seeds fixed.
- Each row's net count is corrections minus regressions, equivalently AdamW
  errors minus Muon errors. `delta_error_pp` has the opposite sign. The exact
  row-level bootstrap resamples pairs within each allocation of size g, using
  g draws with replacement. For each draw, correctness differences take values
  −1, 0 or +1. Convolving the empirical three-point distributions gives the
  distribution of the sum. The first counts reaching 2.5% and 97.5% cumulative
  mass give `net_lo` and `net_hi`. These discrete conditional bounds can collapse
  when few seeds are available. They are diagnostics, with no multiplicity adjustment.
- The overall accuracy gap in pp is 100 times the net count divided by the
  paired-event count. Within a true class, the same calculation gives the recall
  gap. Per-class F1 is 2TP/(2TP+FP+FN), with zero for a zero denominator.
  Per-seed class scores are support-weighted for weighted F1 or averaged for
  macro F1. Average the paired score differences across seeds with equal weights.
  The reported F1 is never computed from a single pooled confusion matrix.
- For score intervals use the original draw order above and a single NumPy
  default RNG seeded at 20261215. For each draw, resample within true classes,
  sharing row multiplicities across arms and seeds. Independently resample
  seed pairs within each original allocation, retaining its size. Recompute all
  per-seed confusion matrices and metrics before averaging. Use 2.5 and 97.5
  percentiles with linear interpolation. Reuse the same draws for rows-only
  and seeds-only sensitivity. Leave-one-seed and leave-one-allocation results
  are ranges. A single allocation has no leave-one-allocation range.
- This retrospective analysis conditions on the class composition and the
  observed allocations, which differ in training commits and instrumentation.
  Reuse of test rows limits generalization. No model selection, threshold search,
  training, checkpoint selection, label editing or ranking of seeds is performed.
  Prediction-only records cannot establish the cause of a persistent error.

## Files in the output directory

| File | Interpretation |
|---|---|
| summary.json | Input digest, seeds, allocation provenance, class counts, confusion matrices, full-precision scores and interval endpoints |
| samples.csv | One record per endpoint and row ID with rates, counts, conditional bounds, prediction sequences and flip seeds |
| persistent_errors.csv | Rows wrong under all seeds and both arms within each endpoint |
| Qwen-200step-always-wrong.csv | The 32 fixed-step test rows with wrong destination counts per optimizer |
| by_class.csv | Mutually exclusive paired outcomes, row counts, FP, error counts and pp contributions |
| by_seed.csv | Per-seed scores, steps, allocation and counts for the full split and each true class |
| frequency.csv | Count of rows at each error count for each arm, including zero-frequency bins |
| seed_stability.csv | Correctness disagreement for all, same-allocation, cross-allocation and individual run IDs |
| transitions.csv | True class × AdamW prediction × Muon prediction, event totals and distinct rows in each cell |
| metrics.csv | Long-form report of each score, interval and sensitivity range |
| figures/*.svg | Eleven standalone vector charts for both fixed-step splits and the seed comparison |
| Qwen-Error-Stability.html | Chinese report with filters, heatmap drill-down, seed traces and local CSV export |

Scores, probabilities and rates are fractions. Fields containing `_pp` are
percentage points. A blank metric is inapplicable. Prediction strings use
pipe separators in the order of `seeds`. Label IDs 0–3 correspond to World,
Sports, Business and Sci/Tech. The `different_wrong` count is a subset of
`both_wrong`. Distinct rows across transition cells can overlap.
