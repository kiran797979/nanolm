import math
import unittest

import torch

from nanolm.experiment import evaluate, make_model, split_text, windows


class ExperimentTests(unittest.TestCase):
    def test_split_boundaries_and_windows(self):
        lines = [f"unique line {index:02d}" for index in range(20)]
        parts = split_text("\n".join(lines))
        self.assertEqual(len(parts["train"].splitlines()), 14)
        self.assertEqual(len(parts["validation"].splitlines()), 3)
        self.assertEqual(len(parts["test"].splitlines()), 3)
        for key in parts:
            x, y = windows(list(range(len(parts[key]))), 4)
            self.assertEqual(x.shape, y.shape)
            self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))

    def test_attention_variants_match_before_training(self):
        cfg = {"vocab_size": 20, "context_length": 8, "emb_dim": 16,
               "n_heads": 4, "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False}
        torch.manual_seed(7)
        manual = make_model(cfg, "manual").eval()
        torch.manual_seed(7)
        sdpa = make_model(cfg, "sdpa").eval()
        tokens = torch.randint(20, (2, 8))
        torch.testing.assert_close(manual(tokens), sdpa(tokens), atol=1e-5, rtol=1e-5)

    def test_perplexity_is_exponential_cross_entropy(self):
        cfg = {"vocab_size": 5, "context_length": 4, "emb_dim": 8,
               "n_heads": 2, "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False}
        model = make_model(cfg, "manual")
        data = windows([0, 1, 2, 3, 4, 0, 1, 2], 4)
        score = evaluate(model, data, 2, "cpu")
        self.assertAlmostEqual(score["perplexity"], math.exp(score["cross_entropy"]))
        self.assertEqual(score["tokens"], 16)


if __name__ == "__main__":
    unittest.main()
