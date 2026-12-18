"""Export the trained model and tokenizer for the browser demo in docs/ (GitHub Pages).

Writes docs/model/weights.bin (float16, tensors back to back), docs/model/manifest.json (name, shape, offset)
and docs/model/tokenizer.json, plus docs/model/check.json: the logits torch gives for a fixed prompt, which
scripts/check_web.mjs compares with the JavaScript forward pass.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch

from tinygpt.bpe import BPETokenizer
from tinygpt.model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "model"
CHECK_PROMPT = "पुणे हे महाराष्ट्रातील"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ROOT / "checkpoints" / "tinygpt-10m" / "best.pt", map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"])).eval()
    model.load_state_dict(ckpt["model"])
    tensors, offset, blobs = [], 0, []
    for name, t in ckpt["model"].items():
        if name == "head.weight":  # tied to tok_emb
            continue
        a = t.float().numpy().astype(np.float16)
        tensors.append({"name": name, "shape": list(a.shape), "offset": offset})
        blobs.append(a.tobytes())
        offset += a.size
    (OUT / "weights.bin").write_bytes(b"".join(blobs))
    manifest = {"config": ckpt["config"], "val_loss": round(float(ckpt["val_loss"]), 3), "tensors": tensors}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    shutil.copy(ROOT / "tokenizer" / "mr_bpe_16k.json", OUT / "tokenizer.json")

    tok = BPETokenizer.load(ROOT / "tokenizer" / "mr_bpe_16k.json")
    ids = tok.encode(CHECK_PROMPT)
    # compare against the float16 weights the browser gets, so only the JS arithmetic can differ
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.half().float())
        logits, _ = model(torch.tensor([ids]))
    last = logits[0, -1]
    check = {"prompt": CHECK_PROMPT, "ids": ids, "top10": torch.topk(last, 10).indices.tolist(),
             "logits_head": [round(float(x), 4) for x in last[:20]]}
    (OUT / "check.json").write_text(json.dumps(check, ensure_ascii=False), encoding="utf-8")
    print(f"{offset:,} params, {offset * 2 / 1e6:.1f} MB, prompt ids {ids}")


if __name__ == "__main__":
    main()
