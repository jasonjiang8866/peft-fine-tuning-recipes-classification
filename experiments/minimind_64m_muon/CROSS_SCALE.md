# MiniMind 64M and 115M on one physical GPU

Does the relative time to the **same** validation loss change with depth once both
training recipes run on the same card? This is a new paired study. It does not
change [Speedrun scoring](SPEEDRUN.md), fit learning rates, capture CUDA Graphs,
or mix timing windows from [the Graph diagnostic](GRAPH.md) into training curves.

## Frozen design

[Study lock](configs/cross_scale.json) · [Runner and independent replay](cross_scale.py)

| Symbol | Model | Blocks | Matrix optimizer | Matrix LR |
| --- | --- | ---: | --- | ---: |
| A | 63,912,192 | 8 | AdamW | 0.000125 |
| B | 63,912,192 | 8 | Muon | 0.01 |
| C | 115,533,888 | 15 | AdamW | 0.000125 |
| D | 115,533,888 | 15 | Muon | 0.01 |

| New seed | First | Second | Third | Fourth |
| ---: | --- | --- | --- | --- |
| 1617 | A | B | D | C |
| 1819 | B | C | A | D |
| 2021 | C | D | B | A |
| 2223 | D | A | C | B |

These seeds exclude all screening, calibration and confirmation seeds in the
original, extended and dense115m settings. Each arm appears once per slot and
each directed within-block transition occurs once. Every cell starts in a
fresh process. Use one visible RTX 4090 or 5090 for all 16 cells. Keep the host
otherwise idle. Avoid changing the software or device between cells.

Within each seed, all four cells share the same frozen permutation of documents.
Each optimizer pair shares initial weights and step-zero loss. Only the projection
matrices change optimizer. AdamW updates the tied embedding/head and norms at
0.0005. The 8-layer model uses the extended schedule, the 15-layer model uses
dense115m. Both use the original 40-step warmup and 1,600-update cosine schedule,
BF16 autocast over FP32 weights, forced Flash SDPA, fixed length 512, effective
batch 16 and microbatch 4. No profiling during measurement. Evaluate on all
512 held-out documents every 20 updates including step zero. Run all 1,600
updates per curve even after a hit.

## Offline and CPU checks

Use the pinned [local setup](README.md#reproduce) and run from this directory.
The plan and verifier import only the Python standard library. Fixture preparation
can use already downloaded model sources and tokenizer files by adding
`--upstream-model /path/to/model`. The preparer verifies their checksums.

~~~bash
python -S cross_scale.py plan --stage confirm
python -m unittest discover -s tests -p test_cross_scale.py -v
python prepare_data.py --fixture --output /tmp/mm-scale-fixture
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python cross_scale.py run --stage cpu \
  --cache /tmp/mm-scale-fixture --output /tmp/mm-scale-check
python -S cross_scale.py verify --stage cpu --output /tmp/mm-scale-check
~~~

The CPU path uses the actual model sizes and optimizers, seed 42, two updates
of four synthetic rows of width 32, microbatch 2, FP32 and math SDPA. It
checks pairing, training, receipts and replay. It returns `unscored` with
no speed, target or scale promotion. Tests with invented CUDA timings exercise
acceptance and rejection logic only.

### Replay the archived CPU check

The [four CPU receipts and traces](results/cross-scale-cpu-20261227.zip)
were produced from the local development revision `5787a79` on top of
`4897f06`. The run records retain that original identifier. Replay checks
the recorded source hashes against this implementation. Each arm saw 197
valid training targets. The paired initial losses match within both depths.
The archive contains no GPU measurements or training corpus.

~~~bash
archive=results/cross-scale-cpu-20261227.zip
echo "e97f07533917a71a9afcd19b7e132c0f0915830adeaf2d8352a1b69a61cb431a  $archive" | sha256sum -c -
scratch=$(mktemp -d)
python -m zipfile -e "$archive" "$scratch"
python -S cross_scale.py verify --stage cpu --output "$scratch"
~~~

## Later hardware work

No provider API, credentials or paid workflow is used. Run the following stages
only on an already attached device with the verified official cache. Use a new
output directory for every run. First measure the unscored 60-update pilot
(seed 42, A/B/D/C) and inspect the four memory peaks and last validation
intervals. Its rough 16-curve estimate multiplies each arm's final interval
by 80 and four seeds. It excludes initial validation, process startup and
environment setup, and is neither a hard deadline nor a cost guarantee.

~~~bash
python cross_scale.py run --stage pilot --cache /path/to/official --output pilot
python -S cross_scale.py verify --stage pilot --output pilot
~~~

After separately checking available time and memory, use the full stage.

~~~bash
python cross_scale.py run --stage confirm --cache /path/to/official --output confirmation
python -S cross_scale.py verify --stage confirm --output confirmation
~~~

## Reading the result

- The common target is validation CE ≤ 4.264989807875573. Use the first
  observed crossing without interpolation. Training time starts before optimizer
  setup and excludes evaluation. Wall time includes subsequent evaluations.
  Preserve the preceding validation time. Steady step time is the median of
  the 20-step segment means from update 40 through 400, in milliseconds.
- Within each seed compute 100 × (1 − Muon / AdamW) for training time, wall
  time and updates. Step cost uses 100 × (Muon / AdamW − 1) on training
  seconds per update through the crossing. Retain negative values. Report
  medians of the four paired changes separately at each scale.
- A missing crossing is right-censored. Retain the endpoint and withhold
  aggregate medians and promotion. A larger model qualifies only when all
  eight pairs reached the target, both training savings medians are at least
  15%, and in every pair Muon crossed strictly before AdamW's preceding
  validation. This is a follow-up rule for one session, not a significance test.
- A changed device, recipe, slot, data order, evaluation schedule or inconsistent
  receipt stops acceptance. Keep the entire output directory private, including
  device identifiers. A complete confirmation has a manifest, plan, 16 receipts,
  16 evaluation traces and a reproducible summary. Replay at the source revision
  that wrote the files. Checksums detect accidental edits, not fabricated origins.
  Preserve partial outputs for diagnosis. There is no automatic retry or resume.
