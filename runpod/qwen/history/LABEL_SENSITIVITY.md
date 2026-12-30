# Do disputed AG News labels change the comparison?

**Removing all 32 persistent errors moves the weighted F1 gap by only
+0.018 percentage points.** The larger sensitivity comes from 258 other
articles where at least one matched seed got different correctness outcomes.
A single reading of the text can move the point estimate in either direction.
No overall gap in the table below excludes zero at the 95% level.

The [frozen replay](ERROR_STABILITY.md) remains the primary result.
We used the 17 Qwen3.5-2B seed pairs at 200 updates and the original 1,024
test rows. The 94,208 archived predictions include other endpoints. Only
34,816 predictions enter these scores. All changes below are retrospective
scoring exercises. They leave the original data, hyperparameters, training,
checkpoints and seed selection unchanged.

[Interactive report](../../../docs/AG-News-Sensitivity.html) ·
[CPU results and checksums](../../../experiments/ag_news_sensitivity/) ·
[Experimental protocol](../../../experiments/ag_news_sensitivity/protocol.md)

## P1 and P2 | One shared reference per article

| Scenario | Rows | Changed | Net | Accuracy [95%] | Macro F1 [95%] | Weighted F1 [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Original labels | 1024 | 0 | +75 | +0.431 [-0.144, +1.040] | +0.428 [-0.143, +1.040] | +0.426 [-0.142, +1.030] |
| Exclude 12 higher-confidence questions | 1012 | 0 | +75 | +0.436 [-0.145, +1.046] | +0.431 [-0.152, +1.046] | +0.429 [-0.151, +1.038] |
| First reading for 12 | 1024 | 12 | +75 | +0.431 [-0.161, +1.034] | +0.427 [-0.162, +1.033] | +0.424 [-0.162, +1.028] |
| Exclude all 15 questions | 1009 | 0 | +75 | +0.437 [-0.146, +1.055] | +0.433 [-0.150, +1.056] | +0.431 [-0.150, +1.049] |
| First reading for 15 | 1024 | 15 | +72 | +0.414 [-0.172, +1.028] | +0.409 [-0.179, +1.022] | +0.407 [-0.180, +1.017] |
| Exclude 32 persistent misses | 992 | 0 | +75 | +0.445 [-0.160, +1.056] | +0.447 [-0.161, +1.065] | +0.444 [-0.157, +1.054] |
| First reading for 32 misses | 1024 | 26 | +72 | +0.414 [-0.184, +1.023] | +0.410 [-0.189, +1.022] | +0.410 [-0.186, +1.019] |
| Switch 32 single-choice differences | 1024 | 32 | +55 | +0.316 [-0.287, +0.959] | +0.325 [-0.278, +0.976] | +0.310 [-0.285, +0.950] |
| Exclude 32 single-choice differences | 992 | 0 | +62 | +0.368 [-0.202, +0.972] | +0.375 [-0.198, +0.986] | +0.360 [-0.203, +0.957] |
| First reading for all 258 | 1024 | 94 | -33 | -0.190 [-0.839, +0.488] | -0.195 [-0.841, +0.473] | -0.163 [-0.792, +0.486] |
| First reading for 55 original alternatives | 1024 | 55 | -14 | -0.080 [-0.626, +0.454] | -0.081 [-0.631, +0.452] | -0.071 [-0.611, +0.453] |
| Switch 24 Sci/Tech to Business | 1024 | 24 | -5 | -0.029 [-0.609, +0.546] | -0.024 [-0.608, +0.550] | -0.036 [-0.616, +0.537] |
| First choice for all 43 dual readings | 1024 | 25 | -3 | -0.017 [-0.592, +0.557] | -0.013 [-0.589, +0.563] | -0.024 [-0.597, +0.549] |
| All 43 as Business | 1024 | 35 | +25 | +0.144 [-0.431, +0.724] | +0.156 [-0.420, +0.739] | +0.128 [-0.443, +0.706] |
| All 43 as Sci/Tech | 1024 | 8 | +80 | +0.460 [-0.155, +1.080] | +0.454 [-0.158, +1.070] | +0.456 [-0.153, +1.070] |

Gaps are Muon minus AdamW in percentage points. Net is the difference in
correct predictions across the seed pairs. The accuracy gap is
`100 × net / (17 × retained rows)`. The replay scores
each seed's confusion matrix before averaging. Macro F1 weights the four
classes equally. Weighted F1 uses the scenario's class counts. Switching
a unanimous error can affect F1 even when the accuracy gap stays constant.

- **P1.** The [prior review](AG_NEWS_AUDIT.md) fixed three nested sets of
  12 higher-confidence questions, 15 questions and 32 persistent misses.
  All arms and seeds miss all 32 under the original labels. Dropping them
  reduces the denominator to 16,864 events. The first readings change only
  26 of the 32 labels. Neither operation constitutes a new benchmark score.
- **P2.** Separately identify rows where exactly one optimizer was right
  on at least one matched seed. These 258 rows reproduce all 451 corrections
  and 376 regressions. By original class the counts are World 102/77,
  Sports 20/19, Business 131/165 and Sci/Tech 198/115. Six additional rows
  differ only in wrong destinations. They stay fixed for P2.
- **Reading procedure.** The 258 sorted IDs were shuffled with Python
  `random.Random(20261223)`. A single model-assisted pass read the English
  titles and descriptions with original labels and votes hidden. The
  [first choice, optional alternative and topic](stability/Qwen-200step-changed-review.csv)
  were recorded before joining them back to the predictions. The reviewer
  knew the broader experiment and had seen related examples. Neither set
  has two independent human labels. Selection by observed outcomes precludes
  estimating a corpus error rate or systematic optimizer bias.

| Original label relative to reading | Rows | Fixes | Losses | Original net | First-choice net |
|---|---:|---:|---:|---:|---:|
| Single choice, agrees | 107 | 179 | 141 | +38 | +38 |
| Single choice, differs | 32 | 56 | 43 | +13 | −7 |
| Two choices, first | 57 | 75 | 96 | −21 | −21 |
| Two choices, second | 55 | 130 | 83 | +47 | −42 |
| Two choices, neither | 7 | 11 | 13 | −2 | −1 |
| Total | 258 | 451 | 376 | +75 | −33 |

The primary P2 check switches only the 32 single-choice disagreements.
They are disjoint from the 32 persistent errors. The change from +75 to
+55 corresponds to a −0.115 pp shift
in the accuracy gap (paired 95% interval −0.551 to +0.316 pp). Including all first choices changes
94 labels. Most of the ensuing swing comes from the 55 stories where
the original class was still a defensible second choice.

### A directional subset and a symmetric check

A post-hoc subset of 24 articles has an original Sci/Tech label, Business
as first choice and Sci/Tech as alternative. Switching just those rows
moves their contribution from +40 to −40, leaving the entire sample at −5.
Keeping any one of seven influential original labels restores a positive
point estimate. Excluding two pairs of thematically related stories from
both analyses (phone sales 1066/1183 and flat-panel TVs 5233/5293) leaves
+66 on original labels and +4 after switching the remaining 20. These
are related-coverage checks, with no claim that the stories are duplicates.

Apply a consistent rule to **all 43** dual Business and Sci/Tech readings,
regardless of preferred order. Keeping the first choice yields −3. Assigning
Business to all yields +25 and assigning Sci/Tech to all yields +80. The
two uniform rules illustrate the danger of interpreting the selected 24
as evidence of a rank reversal.

### Bounds and uncertainty

For each row and candidate label, subtract the AdamW vote count for that
label from the Muon count. Relative to the original contribution, take
the most negative and most positive permitted changes, always allowing
zero. Summing the k largest improvements or declines gives sharp bounds
for **at most k** shared edits to accuracy. No seed-specific relabeling
is allowed. Unchanged rows stay in the denominator of 17,408.

| P2 choices in addition to keeping the original | First k with negative net possible | Net range across all subsets |
|---|---:|---:|
| Single-choice disagreements only | Never | +22 to +108 |
| First choice | 11 | −120 to +162 |
| First or alternate | 10 | −186 to +279 |
| Any class | 9 | −440 to +455 |

These are mathematical limits. They give no mislabeling probabilities,
no suggested edits and no F1 bounds. Each scenario's 20,000 percentile
bootstrap draws share rows across seeds and arms, stratify by scenario
class, and resample seed pairs within the five allocations. The reference
reuses the historical validation-then-test stream. Scenario streams are
derived from their names. For the **change** in accuracy gap on relabeling,
we pair both labelings in a separate stream with the original strata and
the same row and seed weights throughout. These conditional intervals omit
uncertainty in the original audit, selection, repeated events and multiple
comparisons. They do not establish practical equivalence.

For the 12 higher-confidence questions, the observed shift is zero but its
95% interval is −0.034 to +0.034 pp. On 5597 each arm casts 14 Business and
three Sci/Tech votes, yet seeds 45, 48, 52 and 55 disagree. For the 43 dual
readings the first-choice shift is −0.448 pp [−0.896, −0.057]. This post-hoc
contrast concerns movement relative to the original reference. The resulting
accuracy gap of −0.017 pp [−0.592, +0.557] still spans zero.

## P3 | Source and headline cues on independent material

The [fixed lexical comparator](../label_audit.py) uses TF–IDF unigrams
and bigrams with a LinearSVC fitted once to the same reconstructed 8,192
candidates as the earlier review. Of the 12,000 held-out train rows, remove
the original 1,024 validation IDs and three normalized full-text matches
to the fitting or validation rows. Token normalization follows the prior
audit. Different reports about the same event can remain. The cue probe
needs only the train CSV and the archived validation manifest.

| Transformation | Rows | Flips | Fixes | Losses | Wrong to different wrong | Accuracy before / after |
|---|---:|---:|---:|---:|---:|---:|
| Strip recognized wire markers | 10,973 | 77 | 11 | 56 | 10 | 89.237% / 88.827% |
| Same operation, affected rows only | 2,038 | 77 | 11 | 56 | 10 | 91.462% / 89.254% |
| Then remove the entire headline | 10,973 | 429 | 118 | 268 | 43 | 88.827% / 87.460% |

The [mask](../cue_probe.py) targets explicit wire suffixes, leading bylines
and short uppercase datelines. It can miss publishers and can remove useful
information. The headline ablation includes loss of factual content.

For a more controlled contrast we wrote [16 synthetic stories](stability/Qwen-cue-pairs.csv).
Each fixed body appears under two headlines with and without a source name.
With the source hidden, swapping the headline changed 2/8 executive stories
from Business to Sports and 1/8 policy stories from Business to Sci/Tech.
The comparator never selected World on the policy set. Adding the source
changed 1/32 matched predictions across the two headline angles. The 64
variants have no assigned ground truth. These are lexical-model
observations only. Qwen cue sensitivity remains unmeasured.

## Reproduce on CPU

From the repo root use Python 3.12 and NumPy. The two input reviews and
the prediction archive have byte-level checksum guards. Preserve LF endings.

```sh
export OPENBLAS_NUM_THREADS=2
python runpod/qwen/label_sensitivity.py --out results
python -m unittest discover -s tests -p test_qwen_error_stability.py -v
```

`sensitivity.json` holds per-seed confusion matrices, support, every
class metric and the scenario memberships. `sensitivity.csv` summarizes
both arms and paired intervals. `accuracy_shift.csv` pairs the relabeled
and original differences. `changed.csv` and `budgets.csv` contain the
258 contributions and edit bounds. Use smaller positive `--draws` for
smoke tests only.

Use [the pinned local AG News files](AG_NEWS_AUDIT.md#replay-on-cpu)
for the optional probe and private review packet. The probe was run
with NumPy 2.3.5 and scikit-learn 1.8.0. `cue_holdout.csv` uses zero-based
train IDs and class codes in World, Sports, Business, Sci/Tech order.
`cue_variants.csv` contains 64 synthetic inputs and the lexical outputs.

```sh
python runpod/qwen/cue_probe.py --ag-news /path/to/ag_news_csv --out results
python runpod/qwen/blind_review.py --ag-news /path/to/ag_news_csv --out ../AG-News-Blind-Review.html
```

### Next independent check

Give two independent readers separate clean copies of the private HTML.
It contains original news text. Keep generated packets and individual
responses outside version control. Use separate browser profiles, roles
A and B and the same topic guide. Each reader may mark an item unclear.
Export both completed response files before disclosing any original
labels, predictions or prior readings.

```sh
python runpod/qwen/label_sensitivity.py --out ../reviewed --reviewers ../AG-News-A.csv ../AG-News-B.csv
```

The join requires all 290 keys once per role. A shared explicit choice
is the only way to replace a reference in these additional scenarios.
Disagreements and unclear responses retain original labels. The program
records counts by group. Role checks cannot verify reviewer independence.
For the two cue hypotheses, reuse all 64 matched variants on archived Qwen
checkpoints if available, fixing the inference path and all seed pairs
before scoring. Do not use test outcomes for tuning.
