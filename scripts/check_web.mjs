// Check that docs/tinygpt.js gives the same tokens and logits as PyTorch (docs/model/check.json).
//   node scripts/check_web.mjs
import { readFileSync } from "node:fs";
import { GPT, Tokenizer } from "../docs/tinygpt.js";

const dir = new URL("../docs/model/", import.meta.url);
const read = (f) => readFileSync(new URL(f, dir));
const check = JSON.parse(read("check.json"));
const tok = new Tokenizer(JSON.parse(read("tokenizer.json")));
const ids = tok.encode(check.prompt);
if (JSON.stringify(ids) !== JSON.stringify(check.ids)) throw new Error(`tokens differ: ${ids} vs ${check.ids}`);
if (tok.decode(ids) !== check.prompt) throw new Error("decode does not round-trip");

const buf = read("weights.bin");
const model = new GPT(JSON.parse(read("manifest.json")), buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
let logits;
const t0 = performance.now();
for (const id of ids) logits = model.step(id);
const ms = (performance.now() - t0) / ids.length;
const diff = Math.max(...check.logits_head.map((v, i) => Math.abs(v - logits[i])));
const top10 = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]).slice(0, 10);
console.log({ tokens: ids, maxLogitDiff: diff.toFixed(5), top10Match: JSON.stringify(top10) === JSON.stringify(check.top10), msPerToken: ms.toFixed(1) });
if (diff > 1e-2) throw new Error("logits differ from PyTorch");
