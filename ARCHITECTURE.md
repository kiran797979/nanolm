# Architecture inspection

## Upstream baseline

The source is a Python/PyTorch educational repository. Chapter directories contain notebooks and scripts. `pkg/llms_from_scratch/` provides reusable attention, GPT, training, and generation modules, with tests under `pkg/llms_from_scratch/tests/`. No frontend, backend service, or database is part of the core implementation. GitHub Actions cover upstream tests and linting.

`ch03.py` implements masked multihead attention and a PyTorch scaled dot product attention variant. `ch04.py` composes attention, normalization, feedforward layers, token embeddings, and a GPT decoder. `ch05.py` supplies training and loss helpers. Upstream also includes larger model examples and many bonus experiments, which NanoLM does not need to copy into its own code.

## NanoLM design

```mermaid
flowchart LR
  A[Local text corpus] --> B[Deterministic character vocabulary and split]
  B --> C[Fixed token windows]
  C --> D[Upstream GPTModel / GPTModelFast]
  D --> E[Seeded training loop]
  E --> F[Held-out cross entropy and perplexity]
  F --> G[JSON/CSV, plot and research report]
```

NanoLM is a local command line research harness. It has no service, database, or UI. It will keep the upstream tree intact and use only selected modules as a dependency. No architecture defect has been asserted in upstream; the missing elements for this portfolio goal are a paired attention comparison, explicit held-out perplexity, and machine-readable reproducibility metadata.

## Baseline check

Attempted `py -3.12 -m pytest upstream/pkg/llms_from_scratch/tests/test_ch03.py upstream/pkg/llms_from_scratch/tests/test_ch04.py -q` before any project code changes. Result: FAIL at collection startup, `No module named pytest`. Python 3.12 has PyTorch, NumPy, and Matplotlib installed. No upstream tests were removed or modified.
