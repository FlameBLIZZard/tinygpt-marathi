"""Byte-level BPE tokenizer, written from scratch.

Text is split into pre-tokens with a regex, each pre-token becomes its UTF-8 bytes
(ids 0-255), and learned merges join frequent adjacent pairs into new ids.

One deliberate difference from GPT-2's split pattern: GPT-2 matches words with \\p{L}+,
which cuts Devanagari vowel signs (category M, e.g. the "ा" in "मराठी") off the letters
they belong to. Here words are [\\p{L}\\p{M}]+, so a Marathi word stays one pre-token.
"""

from __future__ import annotations

import heapq
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import regex

SPLIT_PATTERN = (
    r"""'s|'t|'re|'ve|'m|'ll|'d"""
    r"""| ?[\p{L}\p{M}]+"""
    r"""| ?\p{N}+"""
    r"""| ?[^\s\p{L}\p{M}\p{N}]+"""
    r"""|\s+(?!\S)|\s+"""
)
EOT = "<|endoftext|>"


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None, pattern: str = SPLIT_PATTERN):
        self.pattern = pattern
        self._re = regex.compile(pattern)
        self.merges: list[tuple[int, int]] = list(merges or [])
        self._ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        self.eot_id = 256 + len(self.merges)
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + 1  # + <|endoftext|>

    # ---------- training ----------

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int,
        pattern: str = SPLIT_PATTERN,
        min_pair_count: int = 2,
        verbose: bool = False,
    ) -> "BPETokenizer":
        """Learn vocab_size - 257 merges (256 byte ids and one special token are fixed)."""
        n_merges = vocab_size - 257
        if n_merges < 0:
            raise ValueError("vocab_size must be at least 257")
        split = regex.compile(pattern)
        word_counts: Counter[str] = Counter()
        for text in texts:
            word_counts.update(split.findall(text))

        words: list[list[int]] = [list(w.encode("utf-8")) for w in word_counts]
        counts: list[int] = list(word_counts.values())

        pair_counts: defaultdict[tuple[int, int], int] = defaultdict(int)
        where: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            c = counts[wi]
            for pair in zip(w, w[1:]):
                pair_counts[pair] += c
                where[pair].add(wi)

        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)
        merges: list[tuple[int, int]] = []

        while len(merges) < n_merges and heap:
            neg, pair = heapq.heappop(heap)
            current = pair_counts.get(pair, 0)
            if current != -neg:  # stale heap entry; re-push the true count
                if current > 0:
                    heapq.heappush(heap, (-current, pair))
                continue
            if current < min_pair_count:
                break
            new_id = 256 + len(merges)
            merges.append(pair)
            touched: dict[tuple[int, int], None] = {}
            for wi in list(where[pair]):
                w = words[wi]
                c = counts[wi]
                for p in zip(w, w[1:]):
                    pair_counts[p] -= c
                    where[p].discard(wi)
                merged: list[int] = []
                i = 0
                while i < len(w):
                    if i + 1 < len(w) and w[i] == pair[0] and w[i + 1] == pair[1]:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(w[i])
                        i += 1
                words[wi] = merged
                for p in zip(merged, merged[1:]):
                    pair_counts[p] += c
                    where[p].add(wi)
                    touched[p] = None
            del pair_counts[pair]
            where.pop(pair, None)
            for p in touched:
                if pair_counts.get(p, 0) > 0:
                    heapq.heappush(heap, (-pair_counts[p], p))
            if verbose and len(merges) % 1000 == 0:
                print(f"  {len(merges):,} merges, last count {current:,}")
        return cls(merges, pattern)

    # ---------- encoding ----------

    def _encode_word(self, word: str) -> list[int]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        ids = list(word.encode("utf-8"))
        ranks = self._ranks
        while len(ids) >= 2:
            best_rank, best_i = None, -1
            for i in range(len(ids) - 1):
                r = ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_rank is None:
                break
            pair = (ids[best_i], ids[best_i + 1])
            new_id = 256 + best_rank
            out, i = [], 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        if len(self._cache) < 2_000_000:
            self._cache[word] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for word in self._re.findall(text):
            out.extend(self._encode_word(word))
        return out

    def decode(self, ids: Iterable[int]) -> str:
        parts = []
        for i in ids:
            if i == self.eot_id:
                parts.append(EOT.encode("utf-8"))
            else:
                parts.append(self.vocab[i])
        return b"".join(parts).decode("utf-8", errors="replace")

    # ---------- persistence ----------

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"pattern": self.pattern, "merges": self.merges, "special": {EOT: self.eot_id}}),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([tuple(m) for m in d["merges"]], d["pattern"])
