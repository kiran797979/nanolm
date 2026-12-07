# NanoLM implementation plan

1. Keep the pinned, licensed upstream ZIP extraction intact and import its GPT modules.
2. Implement a deterministic, locally authored character dataset with disjoint train, validation, and test spans.
3. Compare upstream manual attention and PyTorch scaled dot product attention using equal model shape, seed, optimizer, and token budget.
4. Save actual training loss, held-out loss/perplexity, elapsed time, hardware, configuration, and a plot. Keep claims limited to this small corpus.
5. Add input validation, tests for split isolation and metric calculations, CI, and reproduction instructions.
6. Run a CPU smoke experiment. Record GPU experiment configuration without claiming unexecuted GPU results.
