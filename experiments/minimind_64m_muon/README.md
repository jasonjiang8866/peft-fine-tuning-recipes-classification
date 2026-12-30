# MiniMind-3 Dense · time to the same validation loss

Compare AdamW and native PyTorch Muon on the same randomly initialized, fully trainable MiniMind-3 Dense model. Each seed pair shares its initial weights, tokenized data, sample order and GPU. Muon handles 56 attention/MLP matrices. AdamW handles RMSNorm and the tied input/output weight in both arms. The expected unique parameter count is 63,912,192. [Experiment protocol](PLAN.md)

The [two 4090 studies and their results](EXTENDED.md) cover the original 800-update comparison and a separately selected 1,600-update study with four new seed pairs. Both use the same prepared data.

The [15-layer 115M study](DENSE115M.md) reuses this harness and the same token cache.
It changes depth from 8 to 15, repeats the LR selection, and uses an independent
115M reference to set its primary target. The existing 64M commands keep their defaults.

[MiniMind Speedrun](SPEEDRUN.md) tests length grouping with both optimizers against the frozen 115M target.

[Round 2 · Muon with CUDA Graphs](GRAPH_SPEEDRUN.md) measures time to the same validation CE against fresh AdamW and eager Muon controls.

[Same-device 64M and 115M validation](CROSS_SCALE.md) freezes four new seeds, both optimizers and a shared CE target. The CPU check and short pilot are unscored.

## Reproduce

Run these commands from this directory using Python 3.12. Install PyTorch 2.9.0 from the matching official wheel index. The repository's RunPod image already has the CUDA 12.8 build.

~~~bash
# CPU environment (on a CUDA 12.8 GPU host, use the cu128 wheel index)
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

# Actual 64M model, short deterministic inputs, two optimizer updates per arm
python prepare_data.py --fixture --output /tmp/mm-fixture
MINIMIND_TEST_CACHE=/tmp/mm-fixture python -m unittest discover -s tests -v
OMP_NUM_THREADS=2 python run.py --stage cpu-check --cache /tmp/mm-fixture --output /tmp/mm-cpu

# Official 1.24 GB corpus, prepared once per cache
python prepare_data.py --output /tmp/mm-official
OMP_NUM_THREADS=2 python run.py --stage cpu-check --cache /tmp/mm-official --output /tmp/mm-real-cpu

# On one existing native-bf16 CUDA GPU, in separate output directories
python run.py --stage smoke --cache /tmp/mm-official --output /tmp/mm-smoke
python run.py --stage study --cache /tmp/mm-official --output /tmp/mm-study
python report.py /tmp/mm-study
~~~

Preparation accepts an existing official corpus via `--jsonl PATH` and a local copy of the upstream `model/` directory via `--upstream-model PATH`. It checks file digests, groups NFC-normalized exact duplicates, and verifies the three resulting token files against `configs/splits.json`. CPU integration uses 32-token inputs, 5 evaluation documents and fp32. The GPU profiles use 512-token inputs, 512 evaluation documents and bf16 autocast. CPU timings are engineering checks.

`smoke` runs 20 updates per arm. `study` includes that smoke, six equally budgeted LR trials, an independent 800-update AdamW reference, and three pairs of 800-update confirmations in alternating arm order. The reference freezes the main target at its update-400 validation CE. Step zero records a shared evaluation baseline outside the timer. The training timer starts before optimizer setup and pauses during scheduled validation. The second timer runs through validation completion. GPU runs use the same PyTorch Flash SDPA backend. Timing, split, model, effective batch, optimizer, exact source hashes and GPU metadata travel with each trace.

`pair.json` records the short paired check. In a study, `frozen.json` records target losses and LR selection before confirmation. `paired.csv`, `report.json` and `validation-loss.png` are rebuilt from complete checksummed traces. Each seed has an observed crossing or a censoring time, along with steps and valid tokens. The primary percentage is the median of the within-seed time savings. The common-training-time comparison uses interpolation within observed time brackets.

## RunPod

The manual **MiniMind Dense optimizer experiment** workflow takes `stage` (64M uses `smoke`, `study` or `extended`, 115M uses `smoke-115m` or `dense115m`), `total_usd`, `total_minutes` and `confirm_paid`. With confirmation off it reads the current secure RTX 4090 quote, eligible regions and budget headroom. A confirmed invocation runs one allocation from the reviewed default branch. The controller reserves USD 1 for extras and five minutes for cleanup, checks the allocated rate, and downloads checksummed results before deleting the owned Pod and reading the inventory twice. Actual billing depends on elapsed time through deletion. A provider timeout with unresolved Pod identity requires reconciliation before another create. The evidence artifact includes the quote, allocated region, measured duration, cleanup receipt and the paired results when available.
