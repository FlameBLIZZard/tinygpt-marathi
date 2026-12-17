"""Train the BPE tokenizer on data/train.txt, then encode all splits to uint16 token files."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from tinygpt.bpe import BPETokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def articles(path: Path):
    for art in path.read_text(encoding="utf-8").split("\n\n"):
        if art.strip():
            yield art


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--out", default=str(ROOT / "tokenizer" / "mr_bpe_16k.json"))
    args = p.parse_args()

    t0 = time.time()
    tok = BPETokenizer.train(articles(DATA / "train.txt"), args.vocab_size, verbose=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(out)
    print(f"trained {len(tok.merges):,} merges in {time.time() - t0:.0f}s -> {out}")

    stats = {"vocab_size": tok.vocab_size, "train_seconds": round(time.time() - t0)}
    assert tok.vocab_size <= 65535
    for split in ["train", "val", "test"]:
        t1 = time.time()
        ids: list[int] = []
        n_bytes = 0
        for art in articles(DATA / f"{split}.txt"):
            ids.extend(tok.encode(art))
            ids.append(tok.eot_id)
            n_bytes += len(art.encode("utf-8"))
        arr = np.array(ids, dtype=np.uint16)
        arr.tofile(DATA / f"{split}.bin")
        stats[split] = {"tokens": int(arr.size), "bytes_per_token": round(n_bytes / arr.size, 3)}
        print(f"{split}: {arr.size:,} tokens, {n_bytes / arr.size:.2f} bytes/token ({time.time() - t1:.0f}s)")
    (DATA / "token_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
