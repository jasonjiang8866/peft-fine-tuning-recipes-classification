# Qwen3.5 paired optimizer experiments

## 0.8B baseline and learning-rate screen

The manual Qwen GPU workflow loads the text backbone of the pinned public
Qwen checkpoint and adds a four-class AG News head. The six full-attention
blocks receive rank-16 adapters on q/k/v/o projections. The 18 DeltaNet
blocks stay frozen. Each seed starts two independent processes on the same
Pod. The Muon arm uses native Muon for 48 adapter matrices and AdamW for the
classifier. The baseline uses Trainer's AdamW. Learning rates are fixed recipe
settings, so quality differences are specific to this configuration.

The 12-step smoke suite checks both step-6 restarts before performance testing.
Performance uses seeds 42/43/44, 200 steps each, batch size 8, maximum sequence
length 512, and omits the first 20 steps from timing. Weight and dataset revisions
are pinned in the profiles. The artifact contains per-run timing, peak memory,
loss, accuracy, weighted F1, trainable shapes, software versions and data hashes.

For the original fixed-rate comparison, dispatch qwen-gpu.yml on main with confirm_paid=true.
Select seed-42 for one 200-step pair, seeds-43-44 for the two remaining pairs,
or all for the three-seed matrix. A split run keeps the original arm order. Each
scope runs both smoke restart checks first. Enter the reconciled remaining
allowance for this allocation in remaining_usd (maximum USD 5).
The controller requires the repository or organization Actions secret RUNPOD_API_KEY.
It searches secure capacity globally for one 4090, 3090, or 5090 in that order,
requires CUDA 12.8 or newer, and rejects prices above USD 2/hour. The controller
reserves USD 1 for extras and five minutes for cleanup, then caps the workload
at the smaller of 105 minutes and the time affordable at the allocated rate.
Use a new dispatch only after reconciling previous charges against the total.
Runner interruption can prevent cleanup. Check inventory for the exact
qwen35-<Actions run ID> and its ownership markers before retrying. Keep the
worker.json, allocation.json and cleanup.json artifact together.

For new allocations, cleanup checks the run name, repository, source commit,
image, Pod ID and explicit empty mounts before deletion. If the create response
was lost, the controller records a uniquely matched ID in `allocation.json`
before requesting deletion. An unknown ID cannot yield a successful receipt.
Two consecutive complete inventory reads five seconds apart must show neither
the run name nor the ID. A reappearance or failed read resets the count.
After an ambiguous DELETE the controller keeps checking without resending
the request in that cleanup invocation. Verify `cleanup.json` contains the
same ID, `absent: true` and `successive_absent_reads: 2`. A missing receipt
requires inventory reconciliation before another allocation.

## Short 2B weight transfer check

The opt-in `2b-transfer-smoke` scope exercises the endpoint archive with
one RTX 4090 on reviewed main. It caps the allowance at USD 2 including
USD 1 for extras, with up to 25 minutes of work and 5 minutes for cleanup.
The hourly ceiling is USD 2. A smaller allowance can shorten the window.
The existing manual paid confirmation is required.

Each optimizer runs 12 uninterrupted steps on seed 42 with 256 training
rows and 128 validation rows. Save the full trainable LoRA and classifier
weights at the first step reaching two seconds of synchronized training
and again at step 12. A late or missing crossing fails this diagnostic.
The worker reloads the final and early snapshots on the same frozen model
and compares all validation predictions to the first evaluation of each.
Both arms have `performance_eligible=false`. Use `2b-smoke` separately for
checkpoint restart checks.

The controller uses the same authenticated result polls as the 200-step
dual experiment. It verifies the received bytes, then reads every downloaded
file back from disk. Check all four digests in `weight-downloads.json`
against the `qwen-endpoint-weights` artifact, both sets of reload predictions
in `worker.json`, and the cleanup receipt above. Partial weight uploads
remain useful for diagnostics. Only a complete run passes the check.

## Earlier restart and throughput diagnostics

The first RTX 5090 allocation completed both 12-step AdamW trajectories but
failed the numerical restart check. The first subsequent logged loss difference
was at step 8. See [run 44303141495](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/44303141495).
For the Qwen restart test, use deterministic cuDNN convolution and math SDPA
and fingerprint steps 7 and 8, including both gradient accumulation microbatches.
The first differing digest in resume-comparison.json is diagnostic. The original
tensor tolerances still decide acceptance. The fresh performance processes use
normal kernel selection and collect no resume fingerprints.

[Run 44411232628](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/44411232628)
passed both restarts on an RTX 4090 with zero maximum tensor difference. After
105 minutes, its last snapshot showed performance had started. It contained
no completed performance reports. The four smoke evaluations took 124–127
seconds each. Those measurements cannot locate the delay inside performance.

The controller now saves a live snapshot on each successful poll, including
completed arms, GPU telemetry and the active arm's phase and step. Performance
progress updates every 20 steps with process CPU time, wall time, Torch thread
count and available cgroup v2 CPU quota/throttling counters. Compare deltas
between samples to investigate low utilization. A timed-out run may contain
individual results. Only a passed suite covers its selected scope.


## Validation-selected Muon learning rate

Dispatch `lr-sweep` on main for one secure RTX 4090. The single allocation
runs both smoke restarts, then screens AdamW and Muon at 0.02, 0.006 and 0.002
(Muon only for the latter two) using seed 42. Every full arm trains for 200
steps on the original 8,192 rows. Screening uses 1,024 stratified rows from
the held-out tenth of the AG News training split. The official test split is
only evaluated during confirmation.

The worker locks the Muon rate by maximum validation weighted F1, then minimum
validation loss, then lower learning rate. Fresh paired runs on seeds 43 and
44 evaluate both validation and the original 1,024 test examples. Those test
examples were also used by the published fixed-rate comparison. Compare the
two confirmation seeds separately from the exploratory seed. The controller
recomputes the choice from artifact metrics and checks identical train and
validation hashes across all full runs. Per-arm result files retain both sets
of confirmation metrics. Suite summary tables use validation for this scope.

Use a per-allocation allowance of USD 5 or less, including the existing USD 1
reserve. Reconcile actual usage before another dispatch. This sweep retains
the existing 105-minute ceiling and cleanup verification.

## 2B learning-rate transfer

The 2B scopes use the [pinned Qwen3.5-2B text configuration](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json).
They carry over the Muon adapter rate of 0.002 selected on 0.8B. Head AdamW
and baseline AdamW both use 0.0002. The 24 text layers include six full-attention
layers with q/k/v/o targets, yielding 48 trainable LoRA matrices at rank 16.

| Manual scope | Work on one RTX 4090 |
| --- | --- |
| `2b-smoke` | Compare uninterrupted and step-6-restored runs for both optimizers over 12 steps. Use batch 8, a 512-token cap and one microbatch per step. |
| `2b-seed-42`, `2b-seed-43`, `2b-seed-44` | Run smoke, then one paired 200-step experiment. Seed 43 runs Muon first. |
| `2b-all` | Run smoke, then all three pairs in the same allocation. |

Use the smoke artifact to inspect peak allocated/reserved memory and observed
step times before choosing an allocation size. Smoke uses checkpoint probes,
deterministic kernels and a smaller data subset. Its timing and peak memory
are preliminary. A full seed pair measures the normal training path.
Each dispatch retains the existing per-allocation budget and cleanup checks.

The primary endpoint is paired validation weighted F1. Compare per-seed
differences, then their mean over seeds 42–44. Report test accuracy and
weighted F1 on the previously evaluated test subset as secondary endpoints.
Report step time over the final 180 steps and peak training memory.
Each full arm writes `predictions.json` with validation and test rows of
`[source_row, gold_class, predicted_class]`. Source rows are zero-based in
the pinned AG News train split for validation and test split for testing.
The controller checks each row against the split manifest and recomputes
accuracy and weighted F1. When combining separately dispatched seeds, check
that the manifests and dataset digests match across artifacts.

## 2B baseline and fresh-seed confirmation

### Six fresh seeds at 200 steps

On AG News, both optimizers fine-tuned the same Qwen3.5-2B revision for 200 steps
per seed. Each pair used one RTX 4090 and the same training and evaluation examples.
The table reports validation weighted F1, mean step time over steps 21–200 and peak
allocated training memory. Differences use unrounded F1.

| Seed | AdamW F1 (%) | Muon F1 (%) | Muon − AdamW (pp) | Step ms (AdamW / Muon) | GiB (AdamW / Muon) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 45 | 90.850 | 89.630 | -1.220 | 934 / 999 | 14.19 / 14.18 |
| 46 | 91.597 | 91.897 | +0.300 | 947 / 988 | 14.59 / 14.57 |
| 47 | 89.606 | 91.281 | +1.674 | 952 / 990 | 14.32 / 14.30 |
| 48 | 89.981 | 90.330 | +0.349 | 1079 / 1176 | 11.89 / 11.86 |
| 49 | 91.624 | 91.658 | +0.034 | 1104 / 1180 | 14.01 / 14.00 |
| 50 | 91.480 | 92.272 | +0.792 | 1085 / 1182 | 14.33 / 14.31 |
| Mean | 90.856 | 91.178 | +0.322 | 1017 / 1086 | 13.89 / 13.87 |

Muon won five pairs and AdamW won one. Removing each seed in turn gave mean
differences from +0.051 to +0.630 percentage points. These six seeds satisfied
the prespecified quality-first rule for this fixed-step recipe. Muon took 6.81%
longer per step. On the previously evaluated test subset, mean weighted F1 was
88.292% for AdamW and 88.563% for Muon.

Both batches ran commit `6592992e65c9eb2c569db1366e88c2ad4395a285`.
Download the **qwen-optimizer-evidence** ZIP from each run using the filenames below.

| Archive | Actions run | SHA-256 |
| --- | --- | --- |
| `seeds-45-47.zip` | [Seeds 45–47](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/45293779666) | `06a44aa5dc5992495757f954cd695b9b5ea9156aa277e927baef0510939a6b4e` |
| `seeds-48-50.zip` | [Seeds 48–50](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/45293914752) | `867f6865f2d0723efa9064bc12d42bc88f1b6dc941552e65fcd6791bf8f474d3` |

From the repository root, recompute the paired results from 24,576 prediction rows.

```sh
python -S runpod/qwen/paired_report.py confirmation seeds-45-47.zip seeds-48-50.zip
```

### Original three-seed baseline

[Run 45059026463](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/45059026463)
trained each arm for 200 steps on one RTX 4090. Timing averages steps 21–200.
Memory is peak allocated training memory. Deltas use unrounded validation weighted F1.

| Seed | AdamW F1 (%) | Muon F1 (%) | Muon − AdamW (pp) | Step ms (AdamW / Muon) | GiB (AdamW / Muon) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 91.519 | 91.517 | −0.001 | 1109 / 1193 | 18.02 / 18.00 |
| 43 | 89.457 | 91.752 | +2.295 | 1108 / 1193 | 18.36 / 18.33 |
| 44 | 91.286 | 90.675 | −0.611 | 1099 / 1194 | 17.56 / 17.55 |
| Mean | 90.754 | 91.315 | +0.561 | 1105 / 1193 | 17.98 / 17.96 |

Omitting seed 43 gives −0.306 pp. On the previously evaluated test subset,
mean weighted F1 was 88.615% for AdamW and 89.320% for Muon.

From the repository root, use Python 3.12+ to check the original Actions artifact
ZIP and reproduce the table on CPU. The ZIP contains the allocation, worker and
cleanup records. Its SHA-256 is
`f4988a52bfcba16ec1fd19244ddf45e04075f70382c15076e37cd8a27d598ee6`.

```sh
python -S runpod/qwen/paired_report.py baseline baseline.zip
```

For confirmation, run the manual scopes `2b-seeds-45-47` and `2b-seeds-48-50`
sequentially at the same commit. Use one RTX 4090 per batch and the same
200-step recipe as the baseline. Odd seeds run Muon first and even seeds run
AdamW first. Both batches start with the existing seed-42 checkpoint smoke.
The previous three-pair allocation lasted 62.27 minutes at USD 0.89/hour.
Allow USD 3 per batch including the USD 1 reserve. The runtime allowed by that
budget varies with the live rate and tops out at 105 minutes.

```sh
python -S runpod/qwen/paired_report.py confirmation seeds-45-47.zip seeds-48-50.zip
```

Use the six new seeds for the primary analysis. For each seed, subtract AdamW
validation weighted F1 from Muon validation weighted F1. Report the mean
difference in percentage points, win/tie/loss counts on unrounded scores, and
the range of the six leave-one-seed-out means. Recommend Muon as a
quality-first option if the mean and every leave-one-out mean are positive.
This is a sensitivity check across training seeds. Record step cost, peak
memory and secondary test metrics alongside it. The CPU report verifies
per-example predictions against the manifests, recomputes accuracy and
weighted F1, and checks dataset and manifest hashes against the accepted baseline.

## Equal training time on Qwen3.5-2B

All eight runs on one RTX 4090 reached 180 seconds of synchronized training before the 200-step limit. The primary metric was validation weighted F1. A positive difference in the table favors Muon.

| Seed | AdamW F1 (%) | Muon F1 (%) | Muon − AdamW (pp) | Steps (AdamW / Muon) | Training seconds (AdamW / Muon) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 51 | 91.134 | 90.770 | -0.363 | 164 / 153 | 180.60 / 180.22 |
| 52 | 90.580 | 90.853 | +0.273 | 166 / 153 | 180.72 / 180.65 |
| 53 | 88.717 | 90.319 | +1.602 | 165 / 154 | 180.72 / 180.88 |
| 54 | 91.842 | 90.895 | -0.947 | 165 / 153 | 180.77 / 181.15 |

Muon averaged 90.709% validation weighted F1 and AdamW 90.568% (+0.141 percentage points). Each won two seeds. Dropping one seed at a time gave mean differences from −0.346 to +0.504 points. Dropping seed 53 reversed the sign, so these four pairs do not establish a consistent Muon advantage at 180 seconds.

AdamW averaged 1,095 ms per step and Muon 1,179 ms (+7.68%), including warmup. On the previously evaluated test subset, weighted F1 averaged 87.770% for AdamW and 88.000% for Muon. Mean test accuracy was 87.744% and 88.013%, respectively.

The 12-step checkpoint tests for both optimizers reproduced the uninterrupted runs with zero maximum tensor difference. The Pod in `EUR-IS-2` was confirmed deleted 56.60 minutes after the allocation request. At USD 0.89/hour, estimated GPU cost was USD 0.84.

Download the **qwen-optimizer-evidence** artifact as `equal-time.zip` from [run 46126970962](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/46126970962). The source commit was `2ee3900c3f1db8bbaadce4b07a3882708576a685`. The archive SHA-256 is `936eda725d88c2f26c0f4dd12f1be1e910959a025b917f82184e00fb2859b097`. The CPU command below checks all 16,384 validation and test predictions against their manifests.

### Equal-time protocol

The manual scope `2b-equal-time-180s` uses fresh seeds 51–54. Odd seeds start with Muon and
even seeds start with AdamW. The data, model revision, batch size and
200-step linear learning-rate schedule match the fixed-step protocol.

The timer includes every optimizer step from step 1 and all gradient
accumulation within each step. Finish the first step that reaches 180 seconds,
then evaluate on the original validation and test manifests. The report records
the actual step count, cumulative step time including the final step, whole
training-loop wall time, and end-of-training predictions. Loading and evaluation
are outside the step budget. An arm that finishes 200 steps below 180 seconds
is recorded as `step_limit`. If any arm misses the target the report lists the
individual results and marks the four-pair comparison incomplete.

Use at most USD 3 for the allocation, including USD 1 for extras. The controller
reserves five minutes for cleanup within a 90-minute allocation window and
shortens the work window when required by the live hourly price. To reproduce
the report from the workflow's evidence ZIP, run this from the repository root.

```sh
python -S runpod/qwen/paired_report.py equal-time equal-time.zip
```

The primary endpoint is the four-seed mean of paired validation weighted F1
differences (Muon minus AdamW, in percentage points). Report wins, ties, losses
and the leave-one-seed-out range. Extend the quality-first recommendation to
this budget only when the mean and all four leave-one-out means are positive.
Test weighted F1 and accuracy are secondary.

## Compare both training budgets on seeds 51–54

The [matched 200-step run](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/47671679153) completed all eight arms on one RTX 4090. Validation weighted F1 differences are percentage points, Muon minus AdamW.

| Seed | AdamW at 200 steps (%) | Muon at 200 steps (%) | Gap at 200 steps | Gap at 180 seconds |
| --- | ---: | ---: | ---: | ---: |
| 51 | 91.405 | 92.582 | +1.177 | −0.363 |
| 52 | 91.275 | 91.552 | +0.278 | +0.273 |
| 53 | 90.415 | 91.688 | +1.273 | +1.602 |
| 54 | 91.766 | 91.285 | −0.482 | −0.947 |

The mean gap grew by 0.420 points at 200 steps. Dropping each seed in turn gave changes of +0.047 to +0.670 points. The 200-step run used US-IL-1, the 180-second run EUR-IS-2. The new Pod was confirmed deleted after 50.70 minutes at an estimated GPU cost of USD 0.75. The fixed-step artifact SHA-256 is `d3f3e98a9478285357074d2a06187bee460b5d1bc514977f12b0b362de54206d`.

The previous 200-step confirmation used seeds 45–50. To compare how the
stopping rule affects the observed optimizer gap on the same seeds, use the
manual scope `2b-matched-200-steps`. It runs AdamW and Muon for 200 steps each
on seeds 51–54, with the same starting order, AG News examples, model revision
and 200-step learning-rate schedule as the archived 180-second runs. Timing
includes every step from step 1. The eight fresh runs use one RTX 4090 with a
USD 3 allowance including the USD 1 reserve, and a 90-minute allocation limit
including cleanup.

Save the original **qwen-optimizer-evidence** ZIP as `equal-time.zip` and the
new scope's artifact as `matched-200.zip`. Run this command on CPU from the
repository root. [Original 180-second artifact and run](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/46126970962)

```sh
python -S runpod/qwen/paired_report.py matched-budgets equal-time.zip matched-200.zip
```

For each seed, the report computes the validation weighted F1 gap (Muon minus
AdamW) under each budget, then subtracts the 180-second gap from the 200-step
gap. A positive change means the 200-step result was more favorable to Muon.
Read the four-seed mean alongside the per-seed changes and the range obtained
by dropping one seed at a time. The report also includes actual steps, training
times and secondary test scores for each optimizer. The two budgets use
independent runs on separate allocations, and the 180-second outcomes were
already known when these seeds were selected. Treat the comparison as exploratory.

### Check that the eight runs fit on the allocated host

The matched scope requests the original 180-second run's region, `EUR-IS-2`,
when the live catalog shows capacity there. Otherwise it sends the available
regions. Both optimizers in each seed pair run on the same RTX 4090.

On step 8 of each uninterrupted seed-42 smoke run, the worker saves the median
time for synchronized steps 3–8 in `smoke/<mode>-42/smoke-speed.json`. An
AdamW median above 1,713 ms or a Muon median above 1,794 ms ends the run and
triggers Pod cleanup. Each limit is 1.5 times its reference median. On the
reference host the medians were 1,142 and 1,196 ms. On the host that timed out
they were 7,104 and 7,809 ms. A previous successful host in the same US region
measured 1,002 and 1,008 ms.
[Reference run](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/46126970962)
· [Timed-out run](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/46727166297)
· [Earlier US run](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/45293779666)

After both checkpoint checks pass, `smoke/work-window.json` records whether
the estimated remaining work fits before the cleanup reserve begins. At
reference speed the estimate is 390 seconds per AdamW arm and 410 per Muon
arm, including model loading, 200 steps and evaluation. Each term scales with
its optimizer's measured smoke median. Five minutes cover suite and process
startup. Four pairs therefore need about 58 minutes after smoke at reference
speed. The controller also checks the confirmed Pod rate if it shortens the
work window. Later load or evaluation delays can still exhaust the allocation.
A rejected host ends that dispatch and its evidence remains available in the
Actions artifact.

### Single-trajectory budget comparison on seeds 55–58

Select `2b-dual-180s-200-steps` to train both optimizers for 200 steps on each of four new seeds on one RTX 4090. Odd seeds run Muon first. Every arm uses the pinned AG News examples and 200-step learning-rate schedule. The timer includes each entire synchronized training step from step 1. Snapshots, logging between steps and evaluation are outside the timer.

Save the LoRA matrices and classifier at the first completed step reaching 180 seconds and at step 200. Score the final weights on validation and test. Reload the timed weights on the same frozen backbone and score the same validation rows. A first crossing at step 200 shares the final weights and predictions. An arm below 180 seconds at step 200 has only a fixed-step result.

The primary endpoint is the mean of the four paired validation weighted F1 differences at 180 seconds (Muon minus AdamW). Report the four-seed mean and leave-one-seed-out range only when all four pairs reach the target. A positive mean and four positive leave-one-out means favor Muon under the existing quality criterion. Report the fixed-step comparison for all four seeds regardless of time-target coverage.

One RTX 4090 in US-NC-1 completed all eight arms and both evaluations. Each gap below is Muon minus AdamW in validation weighted F1 percentage points.

| Seed | AdamW steps at 180 s | Muon steps at 180 s | Gap at 180 s (pp) | Gap at 200 steps (pp) |
| ---: | ---: | ---: | ---: | ---: |
| 55 | 168 | 154 | +1.175 | +1.446 |
| 56 | 175 | 160 | +0.647 | +2.106 |
| 57 | 175 | 166 | −1.214 | −0.266 |
| 58 | 166 | 153 | +2.018 | +2.680 |
| Mean | 171 | 158.25 | +0.657 | +1.492 |

At 180 seconds, leaving out any one pair gave a mean advantage of +0.203 to +1.280 points, meeting the prespecified criterion for these four seeds. Over 200 steps AdamW averaged 1,056 ms per step and Muon 1,140 ms. Cleanup confirmed Pod deletion after 74.17 minutes at USD 0.89/hour, for an estimated USD 1.10 in GPU charges. [GPU run](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/48358510029)

The run archived 24,576 prediction rows, synchronized step timings and 16 snapshot SHA-256 digests. The workflow failed while downloading the weight files. The original weights are unavailable. For future runs the worker includes one weight file per authenticated result poll as arms finish. The controller checks each file against the arm manifest and uploads any verified files as **qwen-endpoint-weights** even if a later arm fails.

Download **qwen-optimizer-evidence** from the GPU run as `dual.zip` to reproduce the scores on CPU.

```sh
python -S runpod/qwen/paired_report.py dual-endpoints dual.zip
```

### Independent replication on seeds 59–62

The [seed-42 transfer check](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/51233425271)
retrieved four snapshots and reproduced 512 validation predictions on reload.
That 12-step diagnostic contributes no observations to the optimizer comparison.

The manual `2b-dual-seeds-59-62` scope repeats the seeds 55–58 protocol with four
new training seeds. It keeps the model, LoRA targets, data, learning rates, timer,
and 200-step schedule fixed. Seeds 59 and 61 start with Muon, 60 and 62 with
AdamW. Both optimizers use the same 1,024 validation examples. Test scores
are secondary and use only the final weights. Keep this batch separate from
the frozen historical archive. It measures sensitivity to training randomness
on the existing AG News subsets.

The primary outcome is the mean paired validation weighted F1 difference in
percentage points (Muon minus AdamW) at the first completed step reaching
180 seconds. Require four complete pairs. Count the result as favoring Muon
only if the mean and all four leave-one-seed-out means are positive. Report
the 200-step comparison separately even if an arm misses the time target.
Do not tune or replace seeds based on scores.

This scope allows one manually confirmed RTX 4090 on main, up to USD 3 including
USD 1 reserved for extras. The 85-minute work limit leaves five minutes for
cleanup. The controller shortens the window when the quote requires it. After
the speed and resume checks, the work estimate includes eight more validation
passes (4,220 seconds total at reference speed). There is no automatic retry.

Download both artifacts from the same run. Compare the archive digests printed
by this command with GitHub's SHA-256 digests.

```bash
python -S runpod/qwen/paired_report.py dual-replication \
  qwen-optimizer-evidence.zip qwen-endpoint-weights.zip
```

The CPU report checks the original data and row fingerprints, prediction metrics,
step traces, execution order, removal receipt, and every downloaded file against
the training and transfer manifests. Expect 16 files and 24,576 scored rows
when all eight timed snapshots precede step 200. A crossing on the final step
shares one file. A missed crossing has only the final file and no timed score.
Partial archives are useful for diagnosis and cannot pass the full report.
