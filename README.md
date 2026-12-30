# PEFT Fine-tuning Recipes for Classification

Fine-tune a quantized language model for text classification with LoRA. The default recipe uses Llama-3.2-1B-Instruct. The GPU benchmarks below compare AdamW and Muon on AG News using the public Qwen3.5 text backbones.

## [Interactive research reports](https://jasonjiang8866.github.io/peft-fine-tuning-recipes-classification/)

Explore the paired runs, the first Speedrun timeout and the completed repeat in the browser.
The Chinese-language reports work offline after download.

| Report | Main observation |
| --- | --- |
| [MiniMind-3 64M](https://jasonjiang8866.github.io/peft-fine-tuning-recipes-classification/MiniMind-64M-Muon-4090.html) | Muon saved 46.84% of training time to CE 4.26499 across four paired seeds. |
| [MiniMind-3 115M](https://jasonjiang8866.github.io/peft-fine-tuning-recipes-classification/MiniMind-115M-4090.html) | Muon saved 40.54% to CE 4.31332 and 41.65% at the 64M target. |
| [MiniMind 115M Speedrun and FA2 · W1](https://jasonjiang8866.github.io/peft-fine-tuning-recipes-classification/MiniMind-FA2-W1.html) | The first attempt timed out without a score. Inspect the 11 polling intervals, 42 missing files and 216 offline kernel configurations. |
| [MiniMind 115M Speedrun · Run 02](https://jasonjiang8866.github.io/peft-fine-tuning-recipes-classification/MiniMind-Speedrun-115M-Run02.html) | Grouped Muon saved **47.89%** against fixed AdamW. Fixed Muon saved **48.89%** on the same RTX 4090. Both reached the target at step 520 on all four seeds. |
| [MiniMind 115M Speedrun · Run 02 diagnosis](https://jasonjiang8866.github.io/peft-fine-tuning-recipes-classification/MiniMind-115M-Run02-Diagnosis.html) | Grouped Muon took 1.99% longer to target than fixed Muon. Compare paired training windows with a separate single-update trace. |
| [MiniMind 115M Speedrun · GPU timeline](https://jasonjiang8866.github.io/peft-fine-tuning-recipes-classification/MiniMind-115M-Graph.html) | Grouping removed 46.52% of input positions over 20 steps. Muon event time fell just 0.27% on steps 5–20. Explore the trace and the unscored CUDA Graph protocol. |
| [Qwen3.5-2B error stability](https://jasonjiang8866.github.io/peft-fine-tuning-recipes-classification/Qwen-Error-Stability.html) | On 121 of 1,024 test rows the direction of the correctness change reversed across seeds. |
| [AG News review](https://jasonjiang8866.github.io/peft-fine-tuning-recipes-classification/AG-News-32.html) | Both arms missed 32 rows on every seed. Inspect predictions, review notes and source row IDs. |
| [AG News label sensitivity](https://jasonjiang8866.github.io/peft-fine-tuning-recipes-classification/AG-News-Sensitivity.html) | Inspect 15 scoring scenarios. Excluding the 32 persistent errors moves the weighted F1 gap from +0.426 to +0.444 pp. Both intervals include zero. |

[Offline HTML files](docs/) · [115M measurements](experiments/minimind_64m_muon/DENSE115M.md#115m-result)

## Qwen3.5-2B optimizer results

**On fresh seeds 55–58, Muon led AdamW by 0.657 percentage points in validation weighted F1 at 180 seconds and by 1.492 points at 200 steps.** Each pair ran on an RTX 4090 with the same data and a frozen 8-bit backbone. The Muon arm used Muon at `0.002` for the LoRA matrices and AdamW at `0.0002` for the classifier. The baseline used AdamW at `0.0002` for both.

| Training budget per optimizer | Seeds | AdamW validation weighted F1 | Muon validation weighted F1 | Muon − AdamW (pp) | Muon wins |
| --- | --- | ---: | ---: | ---: | ---: |
| 200 steps, baseline | 42–44 | 90.754% | 91.315% | +0.561 | 1/3 |
| 200 steps, confirmation | 45–50 | 90.856% | 91.178% | +0.322 | 5/6 |
| 200 steps, matched seeds | 51–54 | 91.215% | 91.777% | +0.561 | 3/4 |
| 180 seconds | 51–54 | 90.568% | 90.709% | +0.141 | 2/4 |
| 200 steps, same trajectory | 55–58 | 90.239% | 91.731% | +1.492 | 3/4 |
| 180 seconds, same trajectory | 55–58 | 90.027% | 90.683% | +0.657 | 3/4 |

For seeds 55–58, the 180-second mean advantage remained positive when dropping any one seed (+0.203 to +1.280 points). AdamW led at both endpoints on seed 57. Muon averaged 158.25 steps in the timed budget and AdamW averaged 171. The archived predictions reproduce both endpoints. The workflow failed during weight download after training and evaluation had finished. [Per-seed results, artifacts and replay](runpod/qwen/README.md#single-trajectory-budget-comparison-on-seeds-5558)

At 200 steps the six-seed advantage stayed positive after dropping any one seed, and Muon took 6.81% longer per step. On seeds 51–54 at 180 seconds AdamW averaged 165 steps and Muon 153.25. Omitting seed 53 put AdamW ahead by 0.346 percentage points, so the equal-time result falls short of the same quality criterion. On the same four seeds at 200 steps, leaving one seed out gave a mean Muon advantage of +0.324 to +0.909 points. Mean step time was 910 ms for AdamW and 949 ms for Muon (+4.27%). The two budgets used separate RTX 4090 allocations. [Matched results and CPU reproduction](runpod/qwen/README.md#compare-both-training-budgets-on-seeds-5154)

**Across all 17 fixed-step pairs (seeds 42–58), Muon gained 0.696 percentage points in validation weighted F1 and 0.426 points in test weighted F1.** It won 12/17 and 11/17 pairs respectively. Resampling both seed pairs and shared examples gave a 95% interval of −0.142 to +1.030 points for the test gap. These results describe the existing AG News subsets. The timed comparisons remain separate. [Replay 94,208 predictions offline and inspect class-level results](runpod/qwen/history/README.md)

[Cross-seed error analysis](runpod/qwen/history/ERROR_STABILITY.md) · At 200 steps, switching optimizers changed correctness on 258 of 1,024 test examples. On 121 of them the direction reversed across seeds. Both optimizers missed [32 examples on every seed](runpod/qwen/history/AG_NEWS_AUDIT.md). Only two of those rows can change the mean accuracy gap under a shared label per row.

[Label sensitivity and cue probe](runpod/qwen/history/LABEL_SENSITIVITY.md) · A separate review of the 258 rows shows how Business and Sci/Tech judgments can change the point estimate. All 15 overall accuracy, macro F1 and weighted F1 intervals include zero. [Reproduce the report on CPU](experiments/ag_news_sensitivity/)

[Fixed-step results and runs](runpod/qwen/README.md#2b-baseline-and-fresh-seed-confirmation) · [Equal-time results and CPU reproduction](runpod/qwen/README.md#equal-training-time-on-qwen35-2b) · [Equal-time GPU run](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/46126970962)

## Qwen3.5-0.8B optimizer results

At the initial Muon learning rate of `0.02`, AdamW won all three seeds on test accuracy. A validation sweep selected `0.002` for Muon. At that rate each optimizer won one of the two confirmation seeds on validation weighted F1. The 2B experiments used this selected rate.

<details>
<summary>0.8B per-seed results and learning-rate sweep</summary>

### Fixed Muon learning rate (0.02)

On AG News, AdamW reached **88.48% mean test accuracy** across three training seeds. Muon on the LoRA matrices reached **82.75%**. AdamW led by 3.52–7.23 percentage points in the paired runs.

| Training seed | AdamW accuracy | Muon accuracy | AdamW weighted F1 | Muon weighted F1 |
| --- | ---: | ---: | ---: | ---: |
| 42 | 88.87% | 81.64% | 0.8883 | 0.8150 |
| 43 | 88.28% | 81.84% | 0.8826 | 0.8195 |
| 44 | 88.28% | 84.77% | 0.8825 | 0.8467 |
| **Mean** | **88.48%** | **82.75%** | **0.8845** | **0.8271** |

Each pair trained for 200 optimizer steps on the same RTX 4090 and used the same 1,024 test examples. Both arms used an 8-bit frozen backbone, bf16 compute and 48 rank-16 LoRA matrices. AdamW used a peak learning rate of `2e-4`. The Muon arm used `0.02` for the adapters and AdamW at `2e-4` for the classification head. The comparison covers these fixed learning rates and this training budget.

After excluding the first 20 steps of each run, mean synchronized step time was **1.098 s for AdamW** and **1.135 s for Muon**. Both optimizers also passed the separate 12-step checkpoint test, with zero maximum tensor difference between uninterrupted and resumed runs.

[Seed 42 run](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/44840725315) · [Seeds 43 and 44 run](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/44843308233) · [Reproduction guide](runpod/qwen/README.md) · [Training profile](runpod/qwen/performance.json)

### Validation-selected Muon learning rate (0.002)

At seed 42, Muon validation weighted F1 was 0.8599 at 0.02, 0.8648 at 0.006 and **0.9079 at 0.002**. AdamW scored 0.9083. The screen used 1,024 stratified examples held out from the AG News training split. The winning rate was locked before confirmation. Each optimizer used its own fresh 200-step run for each confirmation seed.

| Seed | Validation F1, AdamW / Muon | Test F1, AdamW / Muon | Test accuracy, AdamW / Muon |
| --- | --- | --- | --- |
| 43 | 0.9061 / 0.9089 | 0.8766 / 0.8856 | 87.70% / 88.57% |
| 44 | 0.8979 / 0.8780 | 0.8787 / 0.8818 | 87.89% / 88.18% |

Muon led by 0.59 percentage points in mean accuracy on the previously used 1,024 test examples. Validation F1 favored a different optimizer at each seed. Mean synchronized step time was 1.011 s for AdamW and 1.107 s for Muon on the same RTX 4090. [Learning-rate screen and paired confirmation](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/45010941362)

</details>

## MiniMind-3 Dense pretraining

On one RTX 4090, the 64M model reached a fixed validation cross-entropy of
4.264990 nats/token in 540–560 updates with Muon on the projection matrices
and 1,000–1,060 updates with AdamW. The median paired training time saving
was **46.84% across four seeds**. Both arms used AdamW for the tied embedding
and normalization weights. [Study design, measurements and limitations](experiments/minimind_64m_muon/EXTENDED.md#extended-64m-result) · [15-layer 115M experiment](experiments/minimind_64m_muon/DENSE115M.md)

[MiniMind Speedrun](experiments/minimind_64m_muon/SPEEDRUN.md) measures how much training time length grouping saves with AdamW and Muon on a single consumer GPU.

## Features

- **Efficient Fine-tuning**: Uses LoRA (Low-Rank Adaptation) for parameter-efficient fine-tuning
- **8-bit Quantization**: Leverages BitsAndBytesConfig for memory-efficient training
- **Interactive Visualization**: Plotly-based training loss and evaluation metrics visualization
- **Multiple Interfaces**: Both Python scripts and Jupyter notebook workflows
- **Automated Setup**: UV-based dependency management and automation scripts

## Quick Start

For an isolated **local RTX 5090 / single-GPU Muon vs AdamW smoke test**,
see [local_gpu/README.md](local_gpu/README.md). It reuses the RunPod validation
suite without launching a cloud GPU or changing the normal training environment.

### Prerequisites

- Python 3.12 or higher
- NVIDIA GPU with CUDA support (recommended)
- [UV package manager](https://github.com/astral-sh/uv) for dependency management

To export the recipe using only its locked notebook dependencies, run the following command.

```bash
uv run --locked --only-group dev jupyter nbconvert --to html finetuning.ipynb
```

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification.git
   cd peft-fine-tuning-recipes-classification
   ```

2. **Install UV (if not already installed):**
   ```bash
   pip install uv
   ```

3. **Set up the environment:**
   ```bash
   uv run setup
   ```

   Or for training-only setup (no Jupyter dependencies):
   ```bash
   uv run setup-training
   ```

### Usage

#### Option 1: Using the Setup Script (Recommended)

**Full setup with Jupyter support:**
```bash
python setup.py setup
```

**Training-only setup (no Jupyter dependencies):**
```bash
python setup.py setup-train
```

**Setup with HuggingFace authentication:**
```bash
python setup.py setup-hf
```

**Run training:**
```bash
python setup.py train
```

**Start Jupyter Notebook:**
```bash
python setup.py notebook
```

**Start Jupyter Lab:**
```bash
python setup.py lab
```

**Generate visualizations:**
```bash
python setup.py visualize
```

**Clean up generated files:**
```bash
python setup.py clean
```

#### Option 2: Using UV Directly

**Install dependencies:**
```bash
uv pip install -e .        # Training only
uv pip install -e .[dev]   # With Jupyter support
```

**Run training:**
```bash
uv run python training.py
```

#### Option 2: Manual Setup

1. **Install dependencies:**
   ```bash
   pip install -e .
   ```

2. **Set up HuggingFace authentication:**
   ```bash
   python jupyter_setup.py
   ```

3. **Run training:**
   ```bash
   python training.py
   ```

4. **Or use the Jupyter notebook:**
   ```bash
   jupyter notebook finetuning.ipynb
   ```

## Optional Llama Muon benchmark

`python training.py` and `python setup.py train` still use Hugging Face Trainer's
default AdamW optimizer. To compare that path with built-in `torch.optim.Muon`,
run the separate benchmark on a CUDA GPU with access to the gated Llama model:

```bash
python benchmark_muon.py --output-dir benchmark_runs
# Short functional run, using the same limits in both independent processes:
python benchmark_muon.py --output-dir benchmark_smoke --max-steps 20 --batch-size 8
```

Each process builds a fresh model and uses seed 42 before initializing the
classification head. The benchmark retains AG News, 8-bit base weights, the
LoRA configuration, warmup, and the one-epoch training recipe. Both arms use
the same batch size and number of steps. The AdamW arm leaves Trainer's
optimizer selection intact. The Muon arm updates only LoRA matrices with
`torch.optim.Muon` (default benchmark LR 0.02); the trainable `score` head is
updated with `torch.optim.AdamW` (recipe LR 2e-4). These are exploratory
learning rates, not a tuned optimizer-quality comparison. Use `--muon-lr` to
try other values. Benchmark runs log loss every step and disable checkpoints;
they evaluate the final model on the same AG News test split.

The recipe's `r=16`, `bias="none"`, and four attention projection targets imply
two matrix adapters per projection per layer. For the model's 16 layers,
2048 hidden units, and 512 key/value projection outputs, the expected shapes
are:

| Trainable target | LoRA A per layer | LoRA B per layer | Matrix count |
| --- | --- | --- | ---: |
| `q_proj`, `o_proj` | `[16, 2048]` | `[2048, 16]` | 64 |
| `k_proj`, `v_proj` | `[16, 2048]` | `[512, 16]` | 64 |
| Saved `score` head | — | `[4, 2048]` | 1 |

That is **128 trainable 2D LoRA matrices plus one 2D classifier weight**,
approximately 3,416,064 trainable elements in total. The head has no bias.
The runner
inspects `model.named_parameters()` *after* PEFT wraps the model; it records
every actual trainable name, shape, and dimension in `adamw.json` and
`muon.json`, and rejects any non-2D LoRA tensor before constructing Muon.
Additional trainable tensors, if introduced by a library/config change, go
to AdamW in the Muon arm. The base model stays frozen.

`comparison.json` summarizes final test accuracy/F1, mean training step time
(CUDA synchronized, excluding the first five optimizer steps by default),
and peak allocated/reserved CUDA MiB per device. Each arm's JSON also contains
per-step loss and step times, total training loss, exact parameter audit, and
library versions. Peak CUDA memory is measured from before model loading
through test evaluation. Step timing excludes data preparation, initial model
loading, validation and test evaluation. A short `--max-steps` run checks the
code path but its final accuracy is not a convergence result.

The project requires Python 3.12 or newer and torch 2.0 or newer.

| Environment | What runs | Upgrade for the Muon arm |
| --- | --- | --- |
| Checked-in `uv.lock`: torch 2.8.0 | AdamW; Muon recorded as skipped | Install PyTorch >=2.9 with matching CUDA wheel/driver in an isolated environment |
| PyTorch build exposing `torch.optim.Muon` | Both benchmark arms | None; the runner detects the feature directly |
| `tonyf/muonium` experiment | Outside this benchmark | Python >=3.12 and PyTorch >=2.12.1 |

PyTorch 2.9 introduced the [built-in optimizer](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html).
[`tonyf/muonium`](https://github.com/tonyf/muonium) provides a separate
DTensor-based implementation.

### Regression tests and CI

Run the lightweight suite from the repository root; it uses only `unittest`
and the Python standard library. `-S` disables site packages, so this command
requires no torch, Transformers, GPU, credentials, or model/dataset downloads:

```bash
python -S -m unittest discover -s tests -v
```

The tests use synthetic parameter names/shapes (including the expected 128
LoRA matrices), exclude frozen tensors, reject non-2D LoRA, route the score
head and other trainable tensors to AdamW, and check feature detection and
optimizer delegation. They execute `training.py` with inert dependency doubles
to check that an unset/empty benchmark switch imports no benchmark code,
passes no optimizer/callback overrides, and preserves the default arguments.
This verifies entry-point wiring, not a real Trainer training run.

CI runs that suite on Python 3.12–3.14. It also exports `finetuning.ipynb`
to HTML with the locked notebook dependencies on Python 3.12 and 3.13.
A separate Python 3.12 job installs only `torch==2.9.0` from the CPU wheel index
and runs `tests/test_optimizer_pair_cpu.py`. Locally, in an environment with
native Muon, run it with:

```bash
python -m unittest discover -s tests -p test_optimizer_pair_cpu.py -v
```

That CPU test performs real Muon and AdamW updates on tiny synthetic tensors,
checks distinct learning rates under `LambdaLR` linear warmup/decay (the
mechanism used by Trainer's default linear schedule), and checks optimizer +
scheduler state restoration against uninterrupted execution. It is explicitly
skipped when torch or native Muon is absent, including in the stdlib CI job.

`OptimizerPair.param_groups` shares the children's dictionaries so scheduler
updates reach both optimizers; `load_state_dict` must reconnect those references
after child optimizers replace their groups. The pair's outer `.state` does
not represent the child states; its `state_dict()` uses nested `muon`/`adamw`
entries. CPU coverage does not establish compatibility with every
Trainer/Accelerate version, mixed precision, checkpoint orchestration, or
integrations that inspect optimizer internals. Benchmark checkpoints remain
disabled, and distributed execution is outside this runner's scope.

The real-GPU results above cover the Qwen3.5 profiles. CUDA validation of the Llama recipe is still pending.

## Training Results Visualization

The training process generates interactive HTML visualizations of the training progress:

### Training Loss Visualization

![Training Loss](assets/loss.png)

The training process automatically generates `train_loss.html` with an interactive Plotly chart showing:
- Training loss per step
- Smoothed loss curves for trend analysis
- Hover tooltips with detailed metrics

### Evaluation Metrics

The system also generates `eval_metrics.html` with comprehensive evaluation metrics including:
- Accuracy progression
- F1 score evolution
- Precision and recall metrics
- Runtime statistics

## Project Structure

```
├── pyproject.toml          # UV project configuration with dependencies
├── setup.py               # Automated setup script for all tasks
├── README.md              # This file
├── LICENSE                # MIT License
├── training.py            # Main training script
├── viz.py                 # Visualization utilities
├── jupyter_setup.py       # Environment setup for Jupyter
├── finetuning.ipynb      # Interactive Jupyter notebook
├── train_loss.html       # Generated training loss visualization
└── eval_metrics.html     # Generated evaluation metrics visualization
```

## Model Configuration

The default configuration uses:
- **Base Model**: `meta-llama/Llama-3.2-1B-Instruct`
- **Dataset**: AG News (4-class news categorization)
- **Quantization**: 8-bit with BitsAndBytesConfig
- **LoRA Configuration**:
  - Rank (r): 16
  - Alpha: 32
  - Dropout: 0.1
  - Target modules: All linear layers

## Customization

### Changing the Model

Edit `training.py` and modify the `MODEL` variable:
```python
MODEL = "meta-llama/Llama-3.2-1B-Instruct"  # Change to your preferred model
```

### Adjusting LoRA Parameters

Modify the LoRA configuration in `training.py`:
```python
lora = LoraConfig(
    r=16,                    # Increase for more parameters
    lora_alpha=32,           # Scaling factor
    lora_dropout=0.1,        # Dropout rate
    bias="none",
    task_type="SEQ_CLS",
    target_modules="all-linear"  # Target specific modules
)
```

### Using Different Datasets

Replace the dataset loading in `training.py`:
```python
ds = load_dataset("your_dataset_name")
```

## Hardware Requirements

**Minimum:**
- 8GB GPU memory (with 8-bit quantization)
- 16GB system RAM

**Recommended:**
- 16GB+ GPU memory
- 32GB+ system RAM
- NVIDIA RTX 3080/4080 or better

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size or enable gradient checkpointing
2. **HuggingFace Authentication**: Run `uv run setup-hf` to configure authentication
3. **Package Conflicts**: Use `uv run clean` to reset the environment

### Environment Variables

Set these environment variables for better control:
```bash
export HUGGINGFACE_HUB_TOKEN="your_token_here"  # For private models
export WANDB_DISABLED="true"                    # Disable Weights & Biases logging
export HF_HOME="/path/to/cache"                 # Custom HuggingFace cache directory
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this code in your research, please consider citing:

```bibtex
@software{peft_classification_recipes,
  title={PEFT Fine-tuning Recipes for Classification},
  author={JYC},
  year={2025},
  url={https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification}
}
```

## Acknowledgments

- [Hugging Face](https://huggingface.co/) for the transformers and PEFT libraries
- [Microsoft](https://github.com/microsoft/LoRA) for the LoRA technique
- [Meta](https://ai.meta.com/llama/) for the Llama model series
- [Plotly](https://plotly.com/) for visualization capabilities

### RunPod CUDA end-to-end validation

The isolated [RunPod deployment kit](runpod/README.md) provides a bootstrap script,
Dockerfile and Pod template settings, plus small smoke/checkpoint-resume and
three-seed performance profiles. It reuses the benchmark optimizer and records
actual Trainer/Accelerate wrapping, int8 layers, bf16 autocast, per-step loss/LR,
CUDA timing, throughput and memory, and accuracy/F1. Existing default training
and dependency minimums are unchanged.

Start with `bash runpod/bootstrap.sh`, then
`bash runpod/run.sh --config runpod/configs/smoke.json --output /workspace/results/smoke-001`
on a single-GPU RunPod with Hugging Face model access. Follow the deployment guide
before running the performance profile. A separate CPU CI job validates real
Trainer/PEFT/Accelerate checkpoint resume without downloads; this does not certify
the Docker image, CUDA kernels, quantized training or GPU benchmark results.
