# NanoLM

NanoLM is a small, reproducible transformer experiment built around the attributed [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) PyTorch code. It tests whether manual masked multihead attention and PyTorch scaled dot product attention produce comparable next-character model results under a matched architecture, starting weights, optimizer, seed, and token budget.

## Problem and features

Language model examples often show a training loss without a clean held-out perplexity comparison. NanoLM adds a deterministic line-based split, matched attention variants, token-weighted cross entropy and perplexity, machine-readable metrics, a training plot, and a report. The included corpus is a deliberately simple synthetic smoke-test dataset, not a language-model benchmark.

## Architecture

```mermaid
flowchart LR
  A[Authored synthetic lines] --> B[Disjoint line splits]
  B --> C[Character IDs and fixed windows]
  C --> D[Upstream GPT decoder]
  D --> E[Manual or scaled dot product attention]
  E --> F[Training and held-out evaluation]
  F --> G[CSV, JSON, PNG]
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for upstream component analysis. The model uses upstream `GPTModel`, `MultiHeadAttention`, and `PyTorchMultiHeadAttention`. NanoLM replaces only each attention module for the SDPA variant and copies Q/K/V and output projection weights so both variants start with equivalent parameters. The rest of the decoder is identical.

## Stack and setup

- Python 3.12, PyTorch 2.10.0 CPU build for the recorded smoke run, standard library tests, optional Matplotlib for a plot.
- Windows PowerShell commands from this directory:

```powershell
py -3.12 data/generate_synthetic.py
py -3.12 -m unittest discover -s tests -v
py -3.12 -m nanolm.experiment
```

For a clean environment, install a compatible PyTorch build from the [official selector](https://pytorch.org/get-started/locally/) and optionally `matplotlib>=3.7,<4`; the original upstream notebooks have separate, broader requirements in `upstream/pyproject.toml`. No API key or service is required. `.env.example` documents optional local settings. The harness only uses command line arguments; it does not read environment variables.

To run a larger experiment, use `py -3.12 -m nanolm.experiment --steps 1000 --context 64 --embedding 128 --heads 4 --layers 2 --output results/cpu-long`. For a GPU run, install a CUDA-enabled PyTorch build first and add `--device cuda`; this configuration has **not** been executed here. The local PyTorch build reports `torch.cuda.is_available() == False` despite the NVIDIA GPU and driver being present.

## Results and reproduction

The actual CPU smoke run used seed 2027, 20 optimizer steps, batch size 8, context 16, a one-layer 15,360-parameter model, and 2,393/510/514 characters in train/validation/test spans. Each variant trains separately from equivalent initialized weights. Results are in [results/cpu-smoke/results.json](results/cpu-smoke/results.json), [history.csv](results/cpu-smoke/history.csv), and the plot below.

![Training loss from the actual CPU smoke run](results/cpu-smoke/training_loss.png)

| Variant | Test cross entropy | Test perplexity | Train seconds |
|---|---:|---:|---:|
| Manual attention | 2.81531 | 16.69835 | 0.214 |
| PyTorch SDPA | 2.81531 | 16.69835 | 0.169 |

Seconds are single-run wall-clock measurements and are not a reliable performance benchmark. The two perplexities agree to the displayed precision on this tiny run. Evaluation averages loss over overlapping context windows, so token positions are counted more than once. See [RESEARCH_REPORT.md](RESEARCH_REPORT.md) for method, limits, and references.

## Testing and API

`python -m unittest discover -s tests -v` checks split boundaries, target alignment, initial attention equivalence, and perplexity arithmetic. The command line accepts `--corpus`, `--output`, `--steps`, `--batch-size`, `--context`, `--embedding`, `--heads`, `--layers`, `--learning-rate`, `--seed`, and `--device`. There is no HTTP API or frontend. Invalid configuration and unavailable CUDA cause explicit errors.

## Decisions, limitations, and attribution

The upstream source is kept as a pinned ZIP extraction in `upstream/` so its license and copyright headers stay intact. The experiment uses a toy character vocabulary and does not measure broad language ability. It uses a single seed, no full ablation grid, and no GPU result. Exact training times depend on the host. See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) and [UPSTREAM.md](UPSTREAM.md). Upstream code is Apache 2.0 licensed; NanoLM's original files carry their own MIT license in [LICENSE](LICENSE).
