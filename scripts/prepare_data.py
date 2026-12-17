"""Download Marathi Wikipedia, clean it, dedupe it, and split train/val/test.

Source: the wikimedia/wikipedia dataset on Hugging Face, snapshot 20231101.mr
(the official Wikipedia dump with wiki markup already stripped).

Writes data/train.txt, data/val.txt, data/test.txt (articles separated by a blank line)
and data/stats.json with the real sizes.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

URL = (
    "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/"
    "20231101.mr/train-00000-of-00001.parquet"
)
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw" / "mrwiki-20231101.parquet"

MIN_ARTICLE_CHARS = 200
MIN_DEVANAGARI_SHARE = 0.5  # of letters; drops lists of English names, tables, bot stubs
VAL_SHARE = 0.01
TEST_SHARE = 0.01
SEED = 1337

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
SPACES = re.compile(r"[ \t ​]+")
BLANKS = re.compile(r"\n{2,}")


def download() -> None:
    if RAW.exists():
        return
    RAW.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL}")
    tmp = RAW.with_suffix(".part")
    urllib.request.urlretrieve(URL, tmp)
    tmp.rename(RAW)


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    lines = [SPACES.sub(" ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    return BLANKS.sub("\n", text).strip()


def devanagari_share(text: str) -> float:
    letters = LETTER.findall(text)
    if not letters:
        return 0.0
    return sum(1 for ch in letters if DEVANAGARI.match(ch)) / len(letters)


def main() -> None:
    download()
    table = pq.read_table(RAW, columns=["text"])
    texts = table.column("text").to_pylist()
    print(f"articles in snapshot: {len(texts):,}")

    seen: set[bytes] = set()
    kept: list[str] = []
    dropped = {"short": 0, "not_marathi": 0, "duplicate": 0}
    for raw in texts:
        t = clean(raw)
        if len(t) < MIN_ARTICLE_CHARS:
            dropped["short"] += 1
            continue
        if devanagari_share(t) < MIN_DEVANAGARI_SHARE:
            dropped["not_marathi"] += 1
            continue
        h = hashlib.sha1(t.encode("utf-8")).digest()
        if h in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(h)
        kept.append(t)

    random.Random(SEED).shuffle(kept)
    n_val = int(len(kept) * VAL_SHARE)
    n_test = int(len(kept) * TEST_SHARE)
    splits = {
        "val": kept[:n_val],
        "test": kept[n_val : n_val + n_test],
        "train": kept[n_val + n_test :],
    }
    stats = {"source": URL, "articles_in_snapshot": len(texts), "dropped": dropped}
    for name, arts in splits.items():
        path = DATA / f"{name}.txt"
        body = "\n\n".join(arts) + "\n"
        path.write_text(body, encoding="utf-8")
        stats[name] = {
            "articles": len(arts),
            "chars": len(body),
            "bytes_utf8": len(body.encode("utf-8")),
        }
    total = sum(stats[s]["bytes_utf8"] for s in splits)
    stats["total_mb"] = round(total / 1e6, 1)
    (DATA / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
