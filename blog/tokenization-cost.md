# Why Marathi costs 6x more on GPT-2: tokenization and Indian languages

*Draft. All numbers come from `scripts/bench_tokens.py` in this repo.*

An LLM never sees letters. It sees **tokens**: chunks of text from a fixed vocabulary.
You pay per token, the context window is measured in tokens, and a model "thinks" one token at a time.
So if a language needs more tokens to say the same thing, everything costs more for its speakers:
more money per API call, less text in the context window, and slower generation.

## The experiment

I took 699 Marathi Wikipedia articles that my tokenizer never saw during training
(895,424 characters, 121,323 words) and counted tokens under four tokenizers.

| Tokenizer | Vocabulary | Tokens | Tokens per word | Characters per token |
|---|---|---|---|---|
| GPT-2 | 50,257 | 1,364,368 | 11.25 | 0.66 |
| cl100k (GPT-4) | 100,277 | 889,582 | 7.33 | 1.01 |
| o200k (GPT-4o) | 200,019 | 348,017 | 2.87 | 2.57 |
| **Mine (Marathi BPE)** | **16,384** | **223,878** | **1.85** | **4.00** |

GPT-2 needs **6.1x as many tokens** as a small Marathi tokenizer for the same text.
Put the other way, the Marathi tokenizer uses **83.6% fewer tokens**, with a vocabulary a third the size.

## Why it happens

**1. Bytes, not letters.** Byte-level BPE starts from UTF-8 bytes.
English letters take 1 byte each, but every Devanagari character takes 3 bytes.
"मराठी" is 5 characters and 15 bytes before any merging happens.

**2. Merges follow the training data.** BPE learns its merges from whatever text it was trained on.
GPT-2's training data was overwhelmingly English, so almost none of its 50,000 merges are Devanagari.
Most Marathi text falls back to raw bytes: 0.66 characters per token means a token is *less than one letter*.

**3. The split rule cuts words apart.** Before merging, GPT-2 splits text with a regex that matches
words as runs of *letters* (`\p{L}`). Devanagari vowel signs such as "ा" and "ी" are not letters in Unicode;
they are *marks* (`\p{M}`). So GPT-2 slices "मराठी" into pieces around its vowel signs before BPE ever runs.
My tokenizer matches `[\p{L}\p{M}]+`, which keeps each Marathi word whole.

## What it means in practice

- **Cost:** at the same price per token, a Marathi user pays roughly 6x what the same text would cost with a Marathi-aware tokenizer on a GPT-2-style model, and about 1.6x with GPT-4o's tokenizer.
- **Context:** a 1,024-token window holds about 90 Marathi words under GPT-2, but about 550 under my tokenizer.
- **Newer models are better, not solved:** o200k is a big improvement over cl100k, yet still needs 55% more tokens than a 16k-vocabulary tokenizer trained on Marathi.

## How I built the tokenizer

Byte-level BPE written from scratch in Python (no `tokenizers` library):
count pre-token frequencies over 224 MB of Marathi Wikipedia, then repeatedly merge the most frequent
adjacent pair, updating only the words that contain it. 16,127 merges took 93 seconds on a desktop CPU.
Code: `src/tinygpt/bpe.py`.
