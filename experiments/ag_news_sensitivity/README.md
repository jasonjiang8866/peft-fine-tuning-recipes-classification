# AG News label sensitivity

[Interactive report](../../docs/AG-News-Sensitivity.html) ·
[Results and methods](../../runpod/qwen/history/LABEL_SENSITIVITY.md) ·
[Protocol and post-hoc checks](protocol.md) ·
[Original 32 cases](../../runpod/qwen/history/AG_NEWS_AUDIT.md)

This is the public CPU snapshot from 2026-12-23. Scores refer to 17
Qwen3.5-2B matched seed pairs at 200 updates. The single reading is a
sensitivity analysis. Independent adjudication and evaluation of the new
cue variants on Qwen are still pending.

## Read the evidence

| File | Contents |
| --- | --- |
| [sensitivity.csv](run/sensitivity.csv) | 15 scenarios × 15 metrics. Each optimizer's mean is a fraction. Muon minus AdamW and the paired 95% intervals are in percentage points. |
| [sensitivity.json](run/sensitivity.json) | Per-seed confusion matrices, class support, selected IDs, changes, edit bounds and related-story checks. Rows are true classes and columns predictions in World, Sports, Business, Sci/Tech order. |
| [accuracy_shift.csv](run/accuracy_shift.csv) | Direct change in the accuracy gap across ten shared-label interventions on the same denominator. Both versions use the same paired draws. |
| [changed.csv](run/changed.csv) | The 258 test IDs with at least one correction or regression and the net contribution under each possible label. |
| [budgets.csv](run/budgets.csv) | Exact minimum and maximum net correct for four sets of allowed changes. Multiply by 100/17,408 to express these bounds in percentage points. |
| [cues.json](run/cues.json) | TF–IDF and LinearSVC results on held-out training rows and synthetic pairs. |
| [cue_holdout.csv](run/cue_holdout.csv) | 10,973 zero-based train IDs with the reference, wire-marker flag and lexical predictions. |
| [cue_variants.csv](run/cue_variants.csv) | 64 **synthetic** texts with predictions. Angle a covers executives or policy, b covers athletes or science. Source 0 hides the outlet, 1 includes it. |
| [checks.csv](checks.csv) | Test names and outcomes extracted from the original two local logs. CPU passed 103 of 107, with four optional Trainer integrations skipped. The standard-library run passed 68 and skipped 39. These counts precede the additional report checks. |

## Verify the published report

From the repository root, Python 3.12 with no third-party packages can
rebuild the page. The checksums cover the eight outputs. The CSV files
use LF line endings. The renderer reads fixed evidence paths and the two
public persistent-error tables. It rejects independent-reader scenarios.

```sh
(cd experiments/ag_news_sensitivity && sha256sum -c SHA256SUMS)
python -S experiments/ag_news_sensitivity/make_report.py --check
python -S -m unittest discover -s tests -p test_research_reports.py -v
```

Omit `--check` to write the HTML to `docs/`. The report has no external
dependencies. Links to source material need an internet connection.

## Replay the experiments

See the [CPU instructions](../../runpod/qwen/history/LABEL_SENSITIVITY.md#reproduce-on-cpu)
for required inputs and the separate [two-reader protocol](../../runpod/qwen/history/LABEL_SENSITIVITY.md#next-independent-check).
The archived environment used Python 3.12, NumPy 2.3.5 and scikit-learn
1.8.0. The following commands write new outputs outside the repository.
The lexical probe alone requires the original train CSV.

```sh
export OPENBLAS_NUM_THREADS=2
python runpod/qwen/label_sensitivity.py --out ../ag-news-replay
python runpod/qwen/cue_probe.py --ag-news /path/to/ag_news_csv --out ../ag-news-replay
python -m unittest discover -s tests -p test_qwen_error_stability.py -v
```

The repository includes the blank offline review template and its
generator. Keep news CSVs, populated review pages, individual answers and
reviewer-derived results private and outside the repository. The report
contains only original analysis, public example IDs and scores. The
synthetic cue texts are separate from the AG News source material.
