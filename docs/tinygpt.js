// TinyGPT-Marathi in plain JavaScript: the BPE tokenizer and the GPT forward pass (with a KV cache),
// matching src/tinygpt/bpe.py and src/tinygpt/model.py. No libraries. Works in the browser and in Node.

// ---------- tokenizer ----------

export class Tokenizer {
  constructor({ pattern, merges, special }) {
    // Python's `regex` syntax here is also valid JavaScript with the u flag.
    this.re = new RegExp(pattern, "gu");
    this.ranks = new Map(merges.map(([a, b], i) => [a * 65536 + b, i]));
    this.vocab = Array.from({ length: 256 }, (_, i) => Uint8Array.of(i));
    for (const [a, b] of merges) {
      const x = this.vocab[a], y = this.vocab[b], z = new Uint8Array(x.length + y.length);
      z.set(x); z.set(y, x.length); this.vocab.push(z);
    }
    this.eot = special["<|endoftext|>"];
    this.enc = new TextEncoder();
    this.dec = new TextDecoder("utf-8", { fatal: false, ignoreBOM: true });
    this.cache = new Map();
  }

  encodeWord(word) {
    if (this.cache.has(word)) return this.cache.get(word);
    let ids = Array.from(this.enc.encode(word));
    while (ids.length >= 2) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < ids.length - 1; i++) {
        const r = this.ranks.get(ids[i] * 65536 + ids[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
      }
      if (best < 0) break;
      const a = ids[best], b = ids[best + 1], out = [];
      for (let i = 0; i < ids.length; i++) {
        if (i + 1 < ids.length && ids[i] === a && ids[i + 1] === b) { out.push(256 + bestRank); i++; }
        else out.push(ids[i]);
      }
      ids = out;
    }
    this.cache.set(word, ids);
    return ids;
  }

  encode(text) {
    return (text.match(this.re) || []).flatMap((w) => this.encodeWord(w));
  }

  // Bytes of these ids; decode them all together, since one Devanagari letter can span two tokens.
  bytes(ids) {
    const parts = ids.filter((i) => i !== this.eot).map((i) => this.vocab[i]);
    const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
    let o = 0;
    for (const p of parts) { out.set(p, o); o += p.length; }
    return out;
  }

  decode(ids) {
    return this.dec.decode(this.bytes(ids));
  }
}

// ---------- model ----------

function f16ToF32(buf) {
  const h = new Uint16Array(buf), out = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const x = h[i], s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 0x1f, m = x & 0x3ff;
    out[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return out;
}

// y = W x + b, with W stored row-major as [out, in] (PyTorch Linear).
function linear(W, b, x, nOut, nIn, y = new Float32Array(nOut)) {
  for (let o = 0; o < nOut; o++) {
    let s = b ? b[o] : 0;
    const row = o * nIn;
    for (let i = 0; i < nIn; i++) s += W[row + i] * x[i];
    y[o] = s;
  }
  return y;
}

function layerNorm(x, w, b, eps = 1e-5) {
  const n = x.length;
  let mean = 0; for (let i = 0; i < n; i++) mean += x[i]; mean /= n;
  let v = 0; for (let i = 0; i < n; i++) v += (x[i] - mean) ** 2; v /= n;
  const r = 1 / Math.sqrt(v + eps), y = new Float32Array(n);
  for (let i = 0; i < n; i++) y[i] = (x[i] - mean) * r * w[i] + b[i];
  return y;
}

// erf with max error 1.5e-7 (Abramowitz and Stegun 7.1.26), for the exact GELU PyTorch uses.
function erf(x) {
  const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
}
const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));

export class GPT {
  constructor(manifest, buffer) {
    this.cfg = manifest.config;
    const all = f16ToF32(buffer);
    this.w = {};
    for (const t of manifest.tensors) {
      const n = t.shape.reduce((a, b) => a * b, 1);
      this.w[t.name] = all.subarray(t.offset, t.offset + n);
    }
    this.reset();
  }

  reset() {
    const { n_layer, block_size, n_embd } = this.cfg;
    this.k = Array.from({ length: n_layer }, () => new Float32Array(block_size * n_embd));
    this.v = Array.from({ length: n_layer }, () => new Float32Array(block_size * n_embd));
    this.pos = 0;
  }

  // Feed one token; returns the logits for the next one.
  step(id) {
    const { n_layer, n_head, n_embd: C, vocab_size: V, block_size } = this.cfg;
    if (this.pos >= block_size) throw new Error("context full");
    const w = this.w, T = this.pos, hd = C / n_head, scale = 1 / Math.sqrt(hd);
    let x = new Float32Array(C);
    for (let i = 0; i < C; i++) x[i] = w["tok_emb.weight"][id * C + i] + w["pos_emb.weight"][T * C + i];
    const att = new Float32Array(T + 1), y = new Float32Array(C);
    for (let l = 0; l < n_layer; l++) {
      const p = `blocks.${l}.`;
      const h = layerNorm(x, w[p + "ln1.weight"], w[p + "ln1.bias"]);
      const qkv = linear(w[p + "attn.qkv.weight"], w[p + "attn.qkv.bias"], h, 3 * C, C);
      this.k[l].set(qkv.subarray(C, 2 * C), T * C);
      this.v[l].set(qkv.subarray(2 * C), T * C);
      const K = this.k[l], Vc = this.v[l];
      for (let hh = 0; hh < n_head; hh++) {
        const o = hh * hd;
        let max = -Infinity;
        for (let t = 0; t <= T; t++) {
          let s = 0;
          for (let i = 0; i < hd; i++) s += qkv[o + i] * K[t * C + o + i];
          att[t] = s * scale; if (att[t] > max) max = att[t];
        }
        let sum = 0;
        for (let t = 0; t <= T; t++) { att[t] = Math.exp(att[t] - max); sum += att[t]; }
        for (let i = 0; i < hd; i++) {
          let s = 0;
          for (let t = 0; t <= T; t++) s += att[t] * Vc[t * C + o + i];
          y[o + i] = s / sum;
        }
      }
      const a = linear(w[p + "attn.proj.weight"], w[p + "attn.proj.bias"], y, C, C);
      for (let i = 0; i < C; i++) x[i] += a[i];
      const h2 = layerNorm(x, w[p + "ln2.weight"], w[p + "ln2.bias"]);
      const f = linear(w[p + "mlp.fc.weight"], w[p + "mlp.fc.bias"], h2, 4 * C, C);
      for (let i = 0; i < f.length; i++) f[i] = gelu(f[i]);
      const m = linear(w[p + "mlp.proj.weight"], w[p + "mlp.proj.bias"], f, C, 4 * C);
      for (let i = 0; i < C; i++) x[i] += m[i];
    }
    x = layerNorm(x, w["ln_f.weight"], w["ln_f.bias"]);
    this.pos++;
    return linear(w["tok_emb.weight"], null, x, V, C); // output head is tied to the token embedding
  }
}

// Sample with temperature and top-k, like GPT.generate in model.py.
export function sample(logits, temperature = 0.8, topK = 50, rand = Math.random) {
  const idx = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]).slice(0, topK);
  const t = Math.max(temperature, 1e-5), max = logits[idx[0]] / t;
  const p = idx.map((i) => Math.exp(logits[i] / t - max));
  let r = rand() * p.reduce((a, b) => a + b, 0);
  for (let j = 0; j < idx.length; j++) { r -= p[j]; if (r <= 0) return idx[j]; }
  return idx[idx.length - 1];
}
