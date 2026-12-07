# NanoLM interview guide

## Architecture and algorithms

The upstream GPT decoder embeds characters and positions, applies a pre-normalized transformer block, and predicts the next character. NanoLM assembles fixed context windows, optimizes next-character cross entropy, then measures token-weighted loss and `exp(loss)` perplexity on separate line spans. The attention comparison swaps only the block's attention module and maps the three projection matrices and output projection into the SDPA implementation.

## Engineering trade-offs

The synthetic dataset makes a fast, deterministic smoke test but does not establish real language-model quality. Overlapping windows improve sample count but repeat token positions in the evaluation metric. A single run cannot establish an inference speed difference. The local GPU is present, yet the installed CPU-only PyTorch build prevents a GPU claim.

## Questions to prepare

1. How does causal masking prevent future-token leakage within a window?
2. Why does the split happen before context windows are generated?
3. How are weights mapped between separate Q/K/V projections and a fused QKV projection?
4. Why is perplexity the exponential of average cross entropy, and how does tokenization change its interpretation?
5. How would you run a multi-seed ablation and report uncertainty?
6. What extra controls would make a reliable SDPA throughput benchmark?
