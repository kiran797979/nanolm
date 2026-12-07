"""Generate an openly reusable, deterministic toy corpus; no external dataset."""
from pathlib import Path

adjectives = ("amber", "blue", "calm", "deep", "eager", "fresh", "green", "high")
objects = ("bird", "cloud", "field", "garden", "harbor", "island", "river", "stone")
lines = [f"sample {i:03d}: the {adjectives[i % 8]} {objects[(i * 3) % 8]} moves at dawn."
         for i in range(80)]
Path(__file__).with_name("synthetic.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
