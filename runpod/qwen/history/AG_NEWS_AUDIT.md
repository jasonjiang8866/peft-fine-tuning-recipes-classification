# What did both optimizers miss on AG News?

Both Qwen3.5-2B recipes missed the same 32 of 1,024 test examples at every
200-step endpoint. A review of their titles and descriptions flagged 15 possible
label problems, 15 category boundaries and two cases worth probing for model
errors. **Only two rows can change the mean paired accuracy gap** if each reviewed
row receives one shared label. The official labels and scores remain unchanged.

[32 review records](stability/Qwen-200step-review.csv) ·
[Votes by optimizer and seed](stability/Qwen-200step-always-wrong.csv) ·
[Original results and uncertainty](ERROR_STABILITY.md)

## One review of a selected subset

| Original class | Label question | Category boundary | Model probe | Total |
|---|---:|---:|---:|---:|
| World | 12 | 3 | 1 | 16 |
| Sports | 0 | 0 | 0 | 0 |
| Business | 2 | 9 | 1 | 12 |
| Sci/Tech | 1 | 3 | 0 | 4 |
| Total | 15 | 15 | 2 | 32 |

The initial reading used shuffled English text with the label and predictions
hidden. It assigned a single topic to 19 items and two plausible topics to 13.
The reviewer had prior exposure to the experiment. There was no independent
second annotation. The final review compared the main event with the recorded
label, predictions and related stories. One primary explanation per row keeps
the counts additive. Causes can overlap. Confidence describes the reviewer's
judgment. Selecting rows by persistent error precludes estimating the corpus
mislabeling rate from this table.

- **Label questions.** Twelve have stronger evidence and three have more
  residual ambiguity (3968, 4359, 6756). Five World items received 34 Sports
  votes each (355, 1533, 2468, 3563, 6089). Test 2468 leads with a 3–2
  baseball result. Train 39025 covers that game under Sports, while train
  36426 focuses on the player's religious observance under World.
- **Boundaries.** Four initially single-topic items had precedents for a
  competing industry or business label. They join 11 initially dual-topic
  items. On 11 of the 15 boundaries the original class and unanimous prediction
  straddle Business and Sci/Tech. Same-event references can disagree, too.
- **Model probes.** The first choice and same-event references support the
  original class. Test 6185 concerns Nike executive succession, but its ESPN
  heading and athlete endorsements could explain 33 Sports votes and one
  Sci/Tech vote. The excerpt omits the CEO title. On 6682 all 34 votes went to
  Sci/Tech. The EPA's use of evidence to set limits could be obscured by the
  headline's emphasis on chemical testing. Neither mechanism has been tested.

## How much evidence does a match provide?

| Test row | Train row | Match | Test / train label |
|---:|---:|---|---|
| 5935 | 93762 | Poetry sent into space, both fields match after normalization | World / Sci/Tech |
| 5431 | 86575 | A 3G launch, identical description | Business / Sci/Tech |
| 6973 | 109445 | Auto emissions litigation, identical description with a different headline focus | World / Business |
| 6682 | 104568 | Chemical tests, identical description | World / World |

The poetry story has no dedicated culture class. Conflicting labels alone
cannot decide which interpretation should win. For 4359, the normalized
desktop-search title occurs in train under World, Business and Sci/Tech.
Normalization decodes numeric and HTML entities, case-folds and compares
sequences of ASCII letters and digits. Exact descriptions use the parsed
strings without those transformations.

The review searched the full train split with unigram and bigram TF–IDF cosine
similarity (English stop words removed, minimum document frequency 2,
sublinear term frequency), then checked names, events and additional coverage.
The CSV records selected references as zero-based `row_id:class` pairs, separated
by pipes, within the indicated split. Some are topical comparisons or contrasts.
The train split contains 120,000 rows. A reference there does not establish
exposure during the 200 updates. Test references were used only for retrospective
reading. No news text is bundled.

A separate fixed TF–IDF and LinearSVC comparator fitted on the reconstructed
8,192-row candidate pool matched 904/1,024 original test labels (88.28% accuracy,
0.8824 **macro F1**). It matched seven original labels among the 32 and missed
both model probes. The comparator provides another reading of the lexical cues.
It cannot adjudicate labels or isolate a Qwen-specific failure.

## Shared-label sensitivity of the accuracy difference

The [frozen projection](predictions.json) contains 94,208 predictions across
all endpoints. Here 17 pairs (seeds 42–58) give 17,408 paired test events and
1,088 individual predictions on the 32 rows. Of those rows, 29 have a single
destination in all 34 predictions. The remaining three explain the entire range.

| Test row | AdamW counts | Muon counts | Possible change to net correct |
|---:|---|---|---:|
| 5597 | 14 Business, 3 Sci/Tech | 14 Business, 3 Sci/Tech | 0 |
| 6185 | 16 Sports, 1 Sci/Tech | 17 Sports | −1 to +1 |
| 6756 | 10 Business, 7 Sci/Tech | 7 Business, 10 Sci/Tech | −3 to +3 |

For one possible label on a row, its contribution is the number of Muon
votes for that label minus the number of AdamW votes for it. The original
contribution of every reviewed row is zero. Hold the other rows fixed.
Allow each selected row any one of the four classes shared across both arms
and all seeds. Summing the per-row minima and maxima gives exact extremes
because each row contributes independently to the numerator. Keep the
denominator at 17 × 1,024. This calculation never stores a new label.

| Rows allowed to vary | Net correct, Muon − AdamW | Mean accuracy gap (pp) |
|---|---:|---:|
| None, original labels | 75 | +0.431 |
| 12 higher-confidence label questions | 75 | +0.431 |
| All 15 label questions | 72 to 78 | +0.414 to +0.448 |
| All 32 reviewed rows | 71 to 79 | +0.408 to +0.454 |

These are deterministic limits conditional on the observed predictions.
The original joint 95% bootstrap interval for accuracy still spans zero
(−0.144 to +1.040 pp). The original **weighted F1** gap is +0.426 pp
(−0.142 to +1.030). F1 depends on class support, false positives and false
negatives. Even moving a unanimous row can change the F1 gap. The accuracy
bounds do not transfer to F1, individual seeds or future samples.

In the **separate 180-second run** (seeds 51–54), 30 of the 32 rows again
had zero hits. Only AdamW seed 52 on 4773 and Muon seed 53 on 5935 matched
the original label. These 256 predictions stay separate. The timed snapshots
for seeds 55–58 have validation predictions only.

## Replay on CPU

From the repository root, Python 3.12 and NumPy suffice for the ID join, counts
and bounds. The review classifications are recorded inputs. The replay checks
them against [the archived endpoints](README.md) and never infers them from votes.

```sh
python runpod/qwen/label_audit.py
OPENBLAS_NUM_THREADS=2 python -m unittest discover -s tests -p test_qwen_error_stability.py -v
```

Optional source checks take local, unmodified
[train.csv and test.csv](https://github.com/mhjabreel/CharCnn_Keras/tree/555590db4219b1243abb1918effd6a7425a2d75f/data/ag_news_csv)
with the [registered checksums](https://github.com/huggingface/datasets/blob/1.18.4/datasets/ag_news/dataset_infos.json).
The [dataset revision](https://huggingface.co/datasets/fancyzhx/ag_news/tree/eb185aade064a813bc0b7f42de02595523103ca4)
uses labels 0–3 in World, Sports, Business, Sci/Tech order. Subtract one from
the CSV class. Source verification covers both 1,024-row label manifests,
the referenced classes and the field matches above. It stops before tokenization.

```sh
python runpod/qwen/label_audit.py --ag-news /path/to/ag_news_csv
# Optional comparator tested with NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0
python runpod/qwen/label_audit.py --ag-news /path/to/ag_news_csv --linear-svc
```

## Follow-up

[Label sensitivity and the CPU cue probe](LABEL_SENSITIVITY.md) reports
exclusion and single-reading scenarios. Independent annotation and new
Qwen predictions remain open.

### Original plan

1. Freeze the row sets of 12, 15 and 32 before rescoring. Have two independent
   readers annotate shuffled text without the original labels, predictions or
   review notes. Record disagreement, allow ambiguity and retain the original
   label for unresolved items. Preserve the official results as the primary table.
2. For each set report exclusion and shared adjudication separately. Recompute
   each seed's accuracy, class supports, class F1, macro F1 and weighted F1 from
   its confusion matrix. Average paired differences across seeds. Reuse the
   [paired design](ERROR_STABILITY.md#definitions-and-uncertainty) with shared
   rows and within-allocation seed draws. Explain any changed denominator.
3. Test the two cue hypotheses on independent validation material with matched
   headlines and source names masked one at a time. This requires new predictions.
   Keep test outcomes out of training, tuning, checkpoint and seed selection.
