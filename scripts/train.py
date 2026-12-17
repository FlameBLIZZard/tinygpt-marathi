"""Train TinyGPT on the encoded Marathi Wikipedia token files.

Logs train/val loss to checkpoints/<run>/log.jsonl, keeps the checkpoint with the best
val loss, and at the end scores that checkpoint on the FULL val and test splits
(every token, non-overlapping windows) -> checkpoints/<run>/results.json.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from tinygpt.model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def get_batch(data: np.ndarray, batch_size: int, block: int, device: str):
    ix = np.random.randint(0, len(data) - block - 1, size=batch_size)
    x = np.stack([data[i : i + block] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1 : i + 1 + block] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)


def lr_at(step: int, max_lr: float, min_lr: float, warmup: int, total: int) -> float:
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def estimate_loss(model, data, batch_size, block, device, ctx, iters) -> float:
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = get_batch(data, batch_size, block, device)
        with ctx:
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def full_split_loss(model, data, block, device, ctx, batch_size=64) -> tuple[float, int]:
    """Mean cross-entropy over every token of a split, in non-overlapping windows."""
    model.eval()
    n_windows = (len(data) - 1) // block
    total, count = 0.0, 0
    for start in range(0, n_windows, batch_size):
        idx = range(start, min(start + batch_size, n_windows))
        x = np.stack([data[i * block : i * block + block] for i in idx]).astype(np.int64)
        y = np.stack([data[i * block + 1 : i * block + block + 1] for i in idx]).astype(np.int64)
        x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
        with ctx:
            _, loss = model(x, y)
        total += loss.item() * y.numel()
        count += y.numel()
    return total / count, count


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="tinygpt-10m")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--n-layer", type=int, default=8)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-iters", type=int, default=50)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()

    train = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(DATA / "val.bin", dtype=np.uint16, mode="r")
    test = np.memmap(DATA / "test.bin", dtype=np.uint16, mode="r")
    vocab = json.loads((DATA / "token_stats.json").read_text())["vocab_size"]

    cfg = GPTConfig(
        vocab_size=vocab, block_size=args.block_size, n_layer=args.n_layer,
        n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout,
    )
    model = GPT(cfg).to(device)
    opt = model.configure_optimizer(args.lr, args.weight_decay)
    n_params = model.num_params()
    tokens_per_step = args.batch_size * args.block_size
    print(f"device={device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'})")
    print(f"params={n_params:,} train_tokens={len(train):,} tokens/step={tokens_per_step:,} "
          f"epochs={args.steps * tokens_per_step / len(train):.2f}")

    out = ROOT / "checkpoints" / args.run
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "log.jsonl").open("w", encoding="utf-8")
    best = float("inf")
    t0 = time.time()
    t_last = t0

    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            tl = estimate_loss(model, train, args.batch_size, args.block_size, device, ctx, args.eval_iters)
            vl = estimate_loss(model, val, args.batch_size, args.block_size, device, ctx, args.eval_iters)
            now = time.time()
            rec = {"step": step, "train_loss": round(tl, 4), "val_loss": round(vl, 4),
                   "lr": lr_at(step, args.lr, args.min_lr, args.warmup, args.steps),
                   "elapsed_s": round(now - t0, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
            if vl < best:
                best = vl
                torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "step": step, "val_loss": vl},
                           out / "best.pt")
        if step == args.steps:
            break

        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.lr, args.min_lr, args.warmup, args.steps)
        x, y = get_batch(train, args.batch_size, args.block_size, device)
        with ctx:
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 and step:
            if device == "cuda":
                torch.cuda.synchronize()
            now = time.time()
            print(f"step {step} loss {loss.item():.4f} {50 * tokens_per_step / (now - t_last):,.0f} tok/s", flush=True)
            t_last = now

    train_seconds = time.time() - t0
    ckpt = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    val_loss, val_tokens = full_split_loss(model, val, args.block_size, device, ctx)
    test_loss, test_tokens = full_split_loss(model, test, args.block_size, device, ctx)
    results = {
        "params": n_params,
        "config": cfg.to_dict(),
        "best_step": ckpt["step"],
        "steps": args.steps,
        "tokens_seen": args.steps * tokens_per_step,
        "train_tokens": int(len(train)),
        "val_loss_full": round(val_loss, 4),
        "val_perplexity": round(math.exp(val_loss), 2),
        "val_tokens": val_tokens,
        "test_loss_full": round(test_loss, 4),
        "test_perplexity": round(math.exp(test_loss), 2),
        "test_tokens": test_tokens,
        "train_minutes": round(train_seconds / 60, 1),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch": torch.__version__,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
