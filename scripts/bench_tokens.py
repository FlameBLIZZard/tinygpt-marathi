"""How many tokens does the same held-out Marathi text cost under each tokenizer?

Uses data/test.txt (articles the tokenizer never saw during training).
Writes results/token_efficiency.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import tiktoken

from tinygpt.bpe import BPETokenizer

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    text = (ROOT / "data" / "test.txt").read_text(encoding="utf-8")
    ours = BPETokenizer.load(ROOT / "tokenizer" / "mr_bpe_16k.json")
    n_chars = len(text)
    n_bytes = len(text.encode("utf-8"))
    n_words = len(text.split())

    counts = {"tinygpt-marathi-bpe-16k": len(ours.encode(text))}
    vocab_sizes = {"tinygpt-marathi-bpe-16k": ours.vocab_size}
    for name in ["gpt2", "cl100k_base", "o200k_base"]:
        enc = tiktoken.get_encoding(name)
        counts[name] = len(enc.encode(text, disallowed_special=()))
        vocab_sizes[name] = enc.n_vocab

    rows = {}
    for name, n in counts.items():
        rows[name] = {
            "vocab_size": vocab_sizes[name],
            "tokens": n,
            "tokens_per_word": round(n / n_words, 3),
            "chars_per_token": round(n_chars / n, 3),
        }
    ours_n = counts["tinygpt-marathi-bpe-16k"]
    result = {
        "text": "data/test.txt (held-out Marathi Wikipedia articles)",
        "chars": n_chars,
        "bytes_utf8": n_bytes,
        "words": n_words,
        "tokenizers": rows,
        "fewer_tokens_than_gpt2_pct": round(100 * (1 - ours_n / counts["gpt2"]), 1),
        "gpt2_tokens_per_ours": round(counts["gpt2"] / ours_n, 2),
    }
    out = ROOT / "results" / "token_efficiency.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
