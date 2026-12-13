# MiniMind-3 64M · Muon time to validation loss

Proposed experiment for `peft-recipes`. On one GPU, how much training wall time does Muon save over AdamW when both train MiniMind-3 Dense from random initialization to the same next-token validation loss?

## Model and optimizer arms

Use the upstream `MiniMindForCausalLM(MiniMindConfig())` and tokenizer from commit `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`. The dense configuration has 8 layers, width 768, 8 query heads, 4 KV heads and a vocabulary of 6,400. Both arms train the full model. The existing `benchmark_muon.py` selects LoRA tensors by name. This experiment needs a selector for the dense model. [Upstream model](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/model/model_minimind.py) · [Existing benchmark](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/blob/265a3beaf54b1533db053f894f94a6b6497f9579/benchmark_muon.py)

| Unique trainable parameters | AdamW arm | Muon arm |
| --- | --- | --- |
| Attention Q/K/V/O and MLP gate/up/down matrices in all 8 blocks | AdamW, screened matrix LR | `torch.optim.Muon`, screened matrix LR |
| Shared embedding/output weight and all RMSNorm weights | AdamW, common auxiliary LR | AdamW, same auxiliary LR |

Derived from the pinned model shapes, the CPU acceptance check expects 56 projection matrices with 58,982,400 elements and 4,929,792 other elements, totaling 63,912,192 unique trainable parameters. Assert identity-based disjointness, complete coverage and a single update of the tied weight. Record the parameter names, shapes and resolved optimizer settings, including Muon's LR adjustment, momentum and Newton–Schulz iteration count.

## Data and paired execution

Use `jingyaogong/minimind_dataset` at revision `312afb4f76391145c6902f765bb51691c09a12f5`, file `pretrain_t2t_mini.jsonl`, published SHA-256 `6dd6716c84ab36897bdbfc7f88e04f4441c48c1ab7ecee88ce0b0e7d4685560c`. Preparation verifies the downloaded bytes. Hash normalized document text before truncation to group exact duplicates. Allocate stable train, LR-tuning and evaluation splits by hash (98/1/1). Select the first 512 unique documents by sorted hash in each held-out split. Save the split and tokenizer fingerprints, pretokenize once, and weight validation CE by the total count of valid shifted target tokens. [Dataset](https://huggingface.co/datasets/jingyaogong/minimind_dataset/blob/main/pretrain_t2t_mini.jsonl) · [Upstream data preparation](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/dataset/lm_dataset.py)

Start with sequence length 512, an effective batch of 16 sequences per optimizer update, bf16 autocast with fp32 trainable weights, and eager execution. Freeze microbatch size, accumulation, attention backend, clipping, decay, warmup/decay schedule and software versions after smoke. Make one initial state and one batch order per seed for both arms. Record their fingerprints, step-zero loss, actual target-token counts and GPU identity. Run each pair serially in fresh processes on the same physical GPU and alternate which optimizer runs first across seeds.

## Run sequence

| Stage | Proposed runs | Completion criterion |
| --- | --- | --- |
| CPU checks | Model audit, tiny synthetic training batch, report fixtures | Shared weights update once, both arms start identically, masked CE and observed/missed threshold fixtures agree with hand calculations. |
| GPU smoke | Two 20-update runs | Finite loss, matching inputs, synchronized timers, peak memory and seconds per update for both arms. Estimate total GPU time from these measurements. |
| LR screen | Seed 17, three rates per arm, 200 updates per rate | Select the lowest step-200 CE on the LR-tuning split. Use the first 200 updates of the 800-update schedule. Proposed matrix LRs are `{0.00025, 0.0005, 0.001}` for AdamW and `{0.005, 0.01, 0.02}` for Muon. Auxiliary AdamW uses `0.0005` in both arms. Freeze both winning rates. |
| Threshold calibration | One AdamW reference, seed 19, 800 updates | Copy the evaluation CE at update 400 into `L_target`. Retain updates 200 and 600 as early and late sensitivity targets. Freeze the numeric targets and the reference training time at update 400 before confirmation. |
| Paired confirmation | Seeds 42, 123 and 456, two arms per seed, 800 updates each | Evaluate every 20 optimizer updates on the same evaluation documents. Finish the full trace for each arm. Write the six traces and reproduce the paired table from those traces. |

## Timing and decision

With data prepared and the paired initial weights loaded, synchronize CUDA and start a monotonic clock immediately before optimizer construction. Count optimizer setup, first-use training kernels, input delivery, forward, backward and updates. Pause the training clock at synchronized boundaries around validation and checkpoint I/O. Keep a second clock running from the same start through the end of each validation. The two times answer how much training a threshold costs and when its result becomes available.

For each seed, `T` is the accumulated training seconds at the **first scheduled validation** with `CE <= L_target`. Report the previous evaluation time alongside `T` to show the sampling resolution. A trace ending above target throughout is right-censored at its last measured time. Retain that row and its bound. Numeric paired savings require both crossing times.

Report seconds saved as `T_AdamW - T_Muon` and percent saved as `100 × (1 - T_Muon / T_AdamW)` for each seed, then take the median of the paired percentages. Include the corresponding end-to-end times, updates and valid tokens to target, measured time per update and peak allocated VRAM. Compare CE at the frozen common training time as a secondary check using the bracketing scheduled evaluations, linear interpolation and the observed timing gap. Mark this check unavailable outside a trace's observed range.

Scale up if all three pairs reach the primary target, Muon is faster in all three, median training time saved is at least 15%, and median paired CE at the common time is at least as good. Treat effects comparable to the evaluation interval as unresolved. If there is a moderate or mixed signal, repeat with two fresh, predeclared seeds (789 and 1011). A resolved saving of 5% or less with consistent direction ends this scale-up attempt. Report a missed target or technical failure explicitly when the six runs cannot establish a numeric decision.

## Implementation deliverables

Keep the implementation under `experiments/minimind_64m_muon/`. The first code change adds `prepare_data.py`, a common `train.py` taking the optimizer arm and seed, `configs/protocol.json` and CPU checks under `tests/`. `report.py` reads per-evaluation JSONL traces and a frozen protocol, then emits one paired table and a validation-loss-versus-training-seconds figure. The CPU checks cover a tied embedding, a partial final validation batch, and first-crossing and censored traces. The first GPU milestone is the 20-update pair with timing and data parity verified.
