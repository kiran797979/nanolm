# Contribution boundary

## Original NanoLM work

- Deterministic corpus generator, line-based split and fixed-window preparation.
- Matched-weight replacement of upstream attention with PyTorch SDPA for a controlled comparison.
- Seeded training harness, validation/test cross entropy and perplexity, JSON/CSV metrics, plot, and research report.
- Experiment-focused tests, command line validation, and reproduction documentation.

## Inherited upstream work

- GPT decoder architecture, manual masked attention, PyTorch attention implementation, layer normalization, feedforward layers, and their tests and book examples come from Sebastian Raschka's `LLMs-from-scratch` repository under Apache 2.0. They are not claimed as personal implementations.
