# TinyGPT-Marathi

[![ci](https://github.com/FlameBLIZZard/tinygpt-marathi/actions/workflows/ci.yml/badge.svg)](https://github.com/FlameBLIZZard/tinygpt-marathi/actions/workflows/ci.yml) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

A GPT and a byte-level BPE tokenizer written from scratch in PyTorch, trained on Marathi Wikipedia on one consumer AMD GPU.

**Try it in your browser:** https://portfolio.aditya-dev.com/tinygpt-marathi/ (the trained weights run in plain JavaScript, [`docs/tinygpt.js`](docs/tinygpt.js), checked against PyTorch by [`scripts/check_web.mjs`](scripts/check_web.mjs)). **Blog post:** [Why Marathi costs 6x more on GPT-2](https://portfolio.aditya-dev.com/tinygpt-marathi/blog.html).

No `transformers`, no `tokenizers`: the model ([`src/tinygpt/model.py`](src/tinygpt/model.py)) and the tokenizer ([`src/tinygpt/bpe.py`](src/tinygpt/bpe.py)) are each about 200 lines.

![Training and validation loss](results/loss_curve.png)

## Results

All numbers are produced by the scripts in this repo and saved in [`results/`](results/).

| What | Result |
|---|---|
| Model size | **10,643,968 parameters** (8 layers, 8 heads, 256 wide, 512-token context, tied embeddings) |
| Corpus | **229 MB** of cleaned Marathi Wikipedia, 69,932 articles, 21.9M training tokens |
| Validation loss (every token of the held-out split) | **3.21** nats/token, perplexity 24.9 |
| Test loss | 3.24 nats/token, perplexity 25.4 |
| Tokenizer-independent | 0.451 bits per byte, 1.151 bits per character (validation) |
| Tokens for the same held-out Marathi text vs GPT-2 | **83.6% fewer** (223,878 vs 1,364,368) |
| Training | 6,000 steps × 32,768 tokens, 13.1 minutes on an RX 7900 XTX (PyTorch 2.9.1 + ROCm 7.2.1, bf16), about 281k tokens/s |

### Tokens needed for the same text

Held-out text: 699 Marathi Wikipedia articles, 895,424 characters, 121,323 words ([`results/token_efficiency.json`](results/token_efficiency.json)).

| Tokenizer | Vocabulary | Tokens | Tokens per word |
|---|---|---|---|
| GPT-2 | 50,257 | 1,364,368 | 11.25 |
| cl100k (GPT-4) | 100,277 | 889,582 | 7.33 |
| o200k (GPT-4o) | 200,019 | 348,017 | 2.87 |
| **This repo** | **16,384** | **223,878** | **1.85** |

Two reasons GPT-2 does so badly: its merges were learned on mostly English text, and its pre-tokenizer splits words on `\p{L}+`, which cuts Devanagari vowel signs (Unicode marks, `\p{M}`) off their letters. This tokenizer splits on `[\p{L}\p{M}]+` instead. The write-up is in [`blog/tokenization-cost.md`](blog/tokenization-cost.md).

### Samples

Prompt `पुणे हे` ("Pune is"), temperature 0.8, top-k 50 ([`results/samples.txt`](results/samples.txt)):

> पुणे हे भारताच्या महाराष्ट्र राज्यातील नांदेड जिल्ह्यातील मुखेड तालुक्यातील एक गाव आहे.
> भौगोलिक स्थान · हवामान
> नैऋत्य मान्सूनमुळे पडणाऱ्या पावसाळ्याचा ऋतू वगळता येथील हवामान सर्वसाधारणपणे कोरडेच असते. …

The grammar and spelling are fluent Marathi, but the facts are wrong: Pune is not a village in Nanded district. The model has learned the **most repeated template on Marathi Wikipedia**: 29.0% of training articles (19.7% of characters) are bot-generated village stubs ("X is a village in Y taluka…"), and the climate sentence above appears word for word in 1,542 of them. A 10M-parameter model trained on this data reproduces its dominant pattern, which is why deduplicating near-identical templates would be the next step.

## How it works

1. **Data** ([`scripts/prepare_data.py`](scripts/prepare_data.py)): the 2023-11-01 Marathi Wikipedia snapshot (94,133 articles), Unicode NFC, whitespace cleanup; drops stubs under 200 characters (20,202), pages under 50% Devanagari (2,534) and exact duplicates (1,465); 98/1/1 split by article.
2. **Tokenizer** ([`scripts/train_tokenizer.py`](scripts/train_tokenizer.py)): byte-level BPE, 16,127 merges learned in 93 s on a CPU by counting pre-token frequencies once and updating only the words that contain each merged pair (a max-heap with lazy deletion picks the next pair).
3. **Model**: decoder-only transformer with pre-LayerNorm, causal multi-head attention (`scaled_dot_product_attention`), 4x GELU MLP, learned positions, weight tying, GPT-2 initialisation.
4. **Training** ([`scripts/train.py`](scripts/train.py)): AdamW (β = 0.9, 0.95, weight decay 0.1 on matrices only), 300-step warmup then cosine decay from 1e-3 to 1e-4, gradient clipping at 1.0, dropout 0.1, bf16 autocast. The checkpoint with the best validation estimate is scored on every token of the validation and test splits.

## Reproduce

Windows with an AMD Radeon GPU (needs Python 3.12; wheel URLs from [AMD's ROCm docs](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html)):

```powershell
uv venv --python 3.12 .venv
$b = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1"
uv pip install --python .venv\Scripts\python.exe "$b/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl" "$b/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl" "$b/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl" "$b/rocm-7.2.1.tar.gz" "$b/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl"
uv pip install --python .venv\Scripts\python.exe -e ".[dev]" matplotlib

.venv\Scripts\python.exe scripts\prepare_data.py     # download + clean (229 MB)
.venv\Scripts\python.exe scripts\train_tokenizer.py  # BPE + encode to uint16
.venv\Scripts\python.exe scripts\bench_tokens.py     # vs GPT-2 / cl100k / o200k
.venv\Scripts\python.exe scripts\train.py            # about 13 min on an RX 7900 XTX
.venv\Scripts\python.exe scripts\sample.py --prompt "पुणे हे"
.venv\Scripts\python.exe scripts\summarize.py
```

On NVIDIA or CPU, install a regular PyTorch build instead; the code only uses standard `torch`.

Tests (`pytest`) cover tokenizer round-trips on Marathi, English and emoji, merge order, save/load, attention causality, weight tying, initial loss and overfitting a single batch.

## License

MIT
