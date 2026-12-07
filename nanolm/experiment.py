"""Reproducible tiny GPT attention comparison. Upstream model remains unmodified."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "upstream" / "pkg"))
from llms_from_scratch.ch03 import PyTorchMultiHeadAttention  # noqa: E402
from llms_from_scratch.ch04 import GPTModel  # noqa: E402

LOGGER = logging.getLogger("nanolm")


def split_text(text: str) -> dict[str, str]:
    """Split on line boundaries before windowing to prevent cross-split windows."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 10:
        raise ValueError("Corpus needs at least 10 nonempty lines")
    first = int(len(lines) * 0.7)
    second = int(len(lines) * 0.85)
    return {
        "train": "\n".join(lines[:first]),
        "validation": "\n".join(lines[first:second]),
        "test": "\n".join(lines[second:]),
    }


def windows(tokens: list[int], context: int) -> tuple[torch.Tensor, torch.Tensor]:
    if context < 2 or len(tokens) <= context:
        raise ValueError("Each split needs more tokens than context; context must be >= 2")
    source = torch.tensor(tokens, dtype=torch.long)
    inputs = torch.stack([source[i:i + context] for i in range(len(source) - context)])
    targets = torch.stack([source[i + 1:i + context + 1] for i in range(len(source) - context)])
    return inputs, targets


def make_model(config: dict, variant: str) -> GPTModel:
    model = GPTModel(config)
    if variant == "manual":
        return model
    if variant != "sdpa":
        raise ValueError(f"Unknown attention variant: {variant}")
    for block in model.trf_blocks:
        old = block.att
        replacement = PyTorchMultiHeadAttention(
            config["emb_dim"], config["emb_dim"], config["n_heads"],
            config["drop_rate"], config["qkv_bias"],
        )
        with torch.no_grad():
            replacement.qkv.weight.copy_(torch.cat(
                [old.W_query.weight, old.W_key.weight, old.W_value.weight], dim=0
            ))
            if config["qkv_bias"]:
                replacement.qkv.bias.copy_(torch.cat(
                    [old.W_query.bias, old.W_key.bias, old.W_value.bias], dim=0
                ))
            replacement.proj.load_state_dict(old.out_proj.state_dict())
        block.att = replacement
    return model


@torch.no_grad()
def evaluate(model: GPTModel, data: tuple[torch.Tensor, torch.Tensor], batch_size: int, device: str) -> dict:
    model.eval()
    inputs, targets = data
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(inputs), batch_size):
        x = inputs[start:start + batch_size].to(device)
        y = targets[start:start + batch_size].to(device)
        logits = model(x)
        loss_sum = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum")
        total_loss += loss_sum.item()
        total_tokens += y.numel()
    loss = total_loss / total_tokens
    return {"cross_entropy": loss, "perplexity": math.exp(loss), "tokens": total_tokens}


def run(args: argparse.Namespace) -> dict:
    if args.steps < 1 or args.batch_size < 1 or args.context < 2:
        raise ValueError("steps and batch size must be positive; context must be >= 2")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but this PyTorch installation cannot use CUDA")
    text = Path(args.corpus).read_text(encoding="utf-8")
    splits = split_text(text)
    vocabulary = sorted(set(text))
    encode = {char: index for index, char in enumerate(vocabulary)}
    datasets = {key: windows([encode[char] for char in value], args.context)
                for key, value in splits.items()}
    config = {
        "vocab_size": len(vocabulary), "context_length": args.context,
        "emb_dim": args.embedding, "n_heads": args.heads,
        "n_layers": args.layers, "drop_rate": 0.0, "qkv_bias": False,
    }
    if args.embedding < 1 or args.layers < 1 or args.heads < 1 or args.embedding % args.heads:
        raise ValueError("embedding/layers/heads must be positive and embedding divisible by heads")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    results = {"config": vars(args).copy(), "model_config": config, "vocabulary": vocabulary,
               "split_characters": {key: len(value) for key, value in splits.items()},
               "variants": {}}
    results["config"]["corpus"] = os.path.relpath(Path(args.corpus).resolve(), PROJECT)
    results["config"]["output"] = os.path.relpath(args.output.resolve(), PROJECT)
    results["corpus_sha256"] = hashlib.sha256(Path(args.corpus).read_bytes()).hexdigest()
    results["environment"] = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                              "device": args.device, "seed": args.seed, "cpu_threads": torch.get_num_threads()}
    history_rows = []
    for variant in ("manual", "sdpa"):
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        model = make_model(config, variant).to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        train_x, train_y = datasets["train"]
        generator = torch.Generator().manual_seed(args.seed)
        LOGGER.info("Training %s with %d parameters", variant, sum(p.numel() for p in model.parameters()))
        started = time.perf_counter()
        for step in range(1, args.steps + 1):
            indices = torch.randint(len(train_x), (args.batch_size,), generator=generator)
            x, y = train_x[indices].to(args.device), train_y[indices].to(args.device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            loss.backward()
            optimizer.step()
            history_rows.append({"variant": variant, "step": step, "train_loss": loss.item()})
        duration = time.perf_counter() - started
        results["variants"][variant] = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "training_seconds": duration,
            "validation": evaluate(model, datasets["validation"], args.batch_size, args.device),
            "test": evaluate(model, datasets["test"], args.batch_size, args.device),
        }
    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["variant", "step", "train_loss"])
        writer.writeheader()
        writer.writerows(history_rows)
    (args.output / "results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for variant in ("manual", "sdpa"):
            rows = [row for row in history_rows if row["variant"] == variant]
            plt.plot([row["step"] for row in rows], [row["train_loss"] for row in rows], label=variant)
        plt.xlabel("Optimizer step")
        plt.ylabel("Training cross entropy")
        plt.legend()
        plt.tight_layout()
        plt.savefig(args.output / "training_loss.png", dpi=150)
        plt.close()
    except ImportError:
        LOGGER.warning("Matplotlib unavailable; plot not generated")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=PROJECT / "data" / "synthetic.txt")
    parser.add_argument("--output", type=Path, default=PROJECT / "results" / "cpu-smoke")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--context", type=int, default=16)
    parser.add_argument("--embedding", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    summary = run(args)
    for variant, metrics in summary["variants"].items():
        print(f"{variant}: test perplexity={metrics['test']['perplexity']:.4f}; training_seconds={metrics['training_seconds']:.3f}")


if __name__ == "__main__":
    main()
