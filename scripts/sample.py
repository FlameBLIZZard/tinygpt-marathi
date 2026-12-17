"""Generate Marathi text from a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from tinygpt.bpe import BPETokenizer
from tinygpt.model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "tinygpt-10m" / "best.pt"))
    p.add_argument("--tokenizer", default=str(ROOT / "tokenizer" / "mr_bpe_16k.json"))
    p.add_argument("--prompt", default="पुणे हे")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load(args.tokenizer)
    ckpt = torch.load(args.ckpt, map_location=device)
    model = GPT(GPTConfig(**ckpt["config"])).to(device).eval()
    model.load_state_dict(ckpt["model"])

    start = torch.tensor([tok.encode(args.prompt)], device=device)
    for i in range(args.n):
        out = model.generate(start, args.max_new_tokens, args.temperature, args.top_k, eot_id=tok.eot_id)
        print(f"--- sample {i + 1} ---")
        print(tok.decode(out[0].tolist()).replace("<|endoftext|>", ""))


if __name__ == "__main__":
    main()
