"""Collect the final numbers into results/summary.json and draw results/loss_curve.png."""

from __future__ import annotations

import ast
import json
import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "checkpoints" / "tinygpt-10m"
RES = ROOT / "results"


def main() -> None:
    RES.mkdir(exist_ok=True)
    run = json.loads((RUN / "results.json").read_text())
    data = json.loads((ROOT / "data" / "stats.json").read_text(encoding="utf-8"))
    tok = json.loads((RES / "token_efficiency.json").read_text())
    shutil.copy(RUN / "log.jsonl", RES / "train_log.jsonl")

    # Loss per token depends on the tokenizer; bits per byte and per character do not.
    val_bytes = data["val"]["bytes_utf8"]
    val_chars = data["val"]["chars"]
    bits = run["val_loss_full"] / math.log(2) * run["val_tokens"]
    summary = {
        **run,
        "corpus_mb": data["total_mb"],
        "corpus_articles": data["train"]["articles"] + data["val"]["articles"] + data["test"]["articles"],
        "val_bits_per_byte": round(bits / val_bytes, 4),
        "val_bits_per_char": round(bits / val_chars, 4),
        "fewer_tokens_than_gpt2_pct": tok["fewer_tokens_than_gpt2_pct"],
    }
    (RES / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    rows = [json.loads(line) for line in (RUN / "log.jsonl").read_text().splitlines() if line.strip()]
    steps = [r["step"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.plot(steps, [r["train_loss"] for r in rows], label="train", color="#2563eb")
    ax.plot(steps, [r["val_loss"] for r in rows], label="validation", color="#ea580c")
    ax.axvline(run["best_step"], color="#64748b", linestyle=":", linewidth=1)
    ax.annotate(f"best checkpoint, step {run['best_step']:,}\nfull validation split: {run['val_loss_full']:.2f}",
                xy=(run["best_step"], run["val_loss_full"]), xytext=(-150, 40),
                textcoords="offset points", fontsize=8, arrowprops={"arrowstyle": "-", "color": "#64748b"})
    ax.set_ylim(2.8, 6.5)
    ax.set_xlabel("training step (32,768 tokens each)")
    ax.set_ylabel("cross-entropy loss (nats per token)")
    ax.set_title("TinyGPT-Marathi, 10.6M parameters, RX 7900 XTX")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RES / "loss_curve.png")


if __name__ == "__main__":
    main()
