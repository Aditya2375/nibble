// unit tests: half precision, block formats, GGUF container, generators, scoring.
import * as Q from "../docs/quant.js";
import { writeGGUF, readGGUF } from "../docs/gguf.js";
import { tensor, outlierColumns, ROWS, COLS, FAMILIES } from "../docs/gen.js";
import * as E from "../docs/eval.js";

let failed = 0;
function ok(c, name) { if (!c) { failed++; console.error("FAIL " + name); } }
const eq = (a, b, name) => ok(JSON.stringify(a) === JSON.stringify(b), `${name}: got ${JSON.stringify(a)}, want ${JSON.stringify(b)}`);
const close = (a, b, name, tol = 1e-9) => ok(Math.abs(a - b) <= tol, `${name}: got ${a}, want ${b}`);

// half precision
eq([Q.f16(1), Q.f16(65504), Q.f16(1e-8), Q.f16(2 ** -24), Q.f16(70000), Q.f16(0)], [1, 65504, 0, 2 ** -24, 65504, 0], "f16 exact values, overflow, underflow");
close(Q.f16(0.1), 0.0999755859375, "f16(0.1)");
eq([Q.f16bits(1), Q.f16bits(-2), Q.f16bits(65504), Q.f16bits(2 ** -24), Q.f16bits(0)], [0x3c00, 0xc000, 0x7bff, 1, 0], "f16 bit patterns");
for (const v of [0.5, -3.25, 0.0999755859375, 1e-5, 60000, -(2 ** -20)]) close(Q.bitsf16(Q.f16bits(Q.f16(v))), Q.f16(v), `f16 bits round trip ${v}`, 0);
close(Q.f16(1 + 2 ** -11), 1, "f16 ties go to even (down)"); close(Q.f16(1 + 3 * 2 ** -11), 1 + 2 ** -9, "f16 ties go to even (up)");

// sizes match the layouts
for (const [name, bytes, per] of [["q8_0", 34, 32], ["q5_0", 22, 32], ["q4_1", 20, 32], ["q4_0", 18, 32], ["q4_K", 144, 256], ["f16", 64, 32]]) {
  const f = Q.FORMATS[name], x = new Float32Array(1024).map((_, i) => Math.sin(i));
  eq([f.encode(x).length, f.bytes(1024)], [(1024 / per) * bytes, (1024 / per) * bytes], `${name} byte size`);
  close(f.bpw(1024), (bytes * 8) / per, `${name} bits per weight`);
}
eq(Q.FORMATS.q4_tensor.bytes(65536), 2 + 32768, "per-tensor 4-bit has one scale");

// hand-computed blocks
{
  const x = new Float32Array(32); x[0] = 1.27;
  const y = Q.roundTrip(Q.FORMATS.q8_0, x).y; close(y[0], 1.27, "q8_0 holds the largest value", 2e-3); ok(y.slice(1).every((v) => v === 0), "q8_0 keeps zeros exact");
  const z = new Float32Array(32); z[5] = -0.8;
  const y4 = Q.roundTrip(Q.FORMATS.q4_0, z).y;
  close(y4[5], -8 * Q.f16(0.1), "q4_0: the largest-magnitude element becomes -8 steps", 1e-7); ok(y4.every((v, i) => i === 5 || v === 0), "q4_0: the other elements are exactly zero");
  const pos = new Float32Array(32); pos[3] = 0.8; // positive extreme: d = 0.8 / -8 = -0.1, q = round(x/d)+8 = 0, decoded = -8 * -0.1
  close(Q.roundTrip(Q.FORMATS.q4_0, pos).y[3], 0.8, "q4_0: a positive extreme also round-trips", 1e-3);
  const ramp = Float32Array.from({ length: 32 }, (_, i) => i * 0.1), d = 3.1 / 15;
  const y1 = Q.roundTrip(Q.FORMATS.q4_1, ramp).y; ok(ramp.every((v, i) => Math.abs(v - y1[i]) <= d / 2 + 1e-3), "q4_1 error is at most half a step");
  const K = Float32Array.from({ length: 256 }, (_, i) => ((i % 32) - 10) * 0.01 * (1 + (i >> 5)));
  const yk = Q.roundTrip(Q.FORMATS.q4_K, K).y; ok(Q.nrmse(K, yk) < 0.06, "q4_K reproduces a smooth ramp in every sub-block: " + Q.nrmse(K, yk));
  eq(Q.FORMATS.q4_K.encode(new Float32Array(256)).every((b) => b === 0), true, "all zeros encode to all zero bytes");
}
// decode(encode(x)) is what roundTrip returns, and encoding is deterministic
for (const name of Q.FORMATS ? Object.keys(Q.FORMATS) : []) {
  const f = Q.FORMATS[name], x = E.tens("gaussian").slice(0, 1024), a = f.encode(x), b = f.encode(x);
  ok(a.every((v, i) => v === b[i]), `${name} is deterministic`);
  const y = f.decode(a, 1024); ok(y.every((v) => Number.isFinite(v)), `${name} decodes to finite values`);
  ok(Q.nrmse(x, y) < 0.2, `${name} error is bounded on a gaussian block`);
}
// mechanism behind the outlier table: one huge element in a block
{
  const bulk = Float32Array.from({ length: 32 }, (_, i) => 0.02 * Math.sin(i * 7.3 + 1));
  const o = Float32Array.from(bulk); o[0] = 1.28;
  const err = (fmt) => { const y = Q.roundTrip(Q.FORMATS[fmt], o).y; let e = 0, s = 0; for (let i = 1; i < 32; i++) { e += (o[i] - y[i]) ** 2; s += o[i] ** 2; } return Math.sqrt(e / s); };
  ok(err("q4_0") > 0.95, "q4_0 with one outlier rounds the rest to zero (error ~100% on the rest): " + err("q4_0"));
  ok(err("q8_0") < 0.3, "q8_0 keeps the rest: " + err("q8_0"));
  ok(err("q4_1") > err("q4_0") * 0.9, "q4_1 with one outlier is no better than zeroing the rest: " + err("q4_1"));
}

// GGUF
{
  const data = Uint8Array.from({ length: 70 }, (_, i) => i);
  const file = writeGGUF({ kv: [["general.name", "string", "t"], ["x.count", "u32", 7], ["x.big", "u64", 2 ** 40], ["x.f", "f32", 0.5], ["x.ok", "bool", true]], tensors: [{ name: "a", dims: [2, 35], type: 8, data }, { name: "bb", dims: [70], type: 0, data: data.slice(0, 5) }] });
  const r = readGGUF(file);
  eq(r.version, 3, "version 3"); eq(r.kv, { "general.name": "t", "x.count": 7, "x.big": 2 ** 40, "x.f": 0.5, "x.ok": true, "general.alignment": 32 }, "metadata round trip");
  eq(r.tensors, [{ name: "a", dims: [2, 35], type: 8, offset: 0 }, { name: "bb", dims: [70], type: 0, offset: 96 }], "tensor infos, offsets aligned to 32");
  ok(r.dataStart % 32 === 0 && r.dataStart >= r.headerEnd, "tensor data starts on the alignment");
  eq([...file.subarray(r.dataStart, r.dataStart + 70)], [...data], "payload is where the info says");
  eq([...file.subarray(r.dataStart + 96, r.dataStart + 101)], [0, 1, 2, 3, 4], "second payload at its offset");
  eq(file.length, r.dataStart + 96 + 32, "file ends after the last padded tensor");
  eq([...file.subarray(0, 4)], [0x47, 0x47, 0x55, 0x46], "magic is GGUF");
  const thrown = (f) => { try { f(); return false; } catch { return true; } };
  ok(thrown(() => readGGUF(new Uint8Array(10))), "too short is rejected");
  ok(thrown(() => readGGUF(Uint8Array.from(file, (v, i) => (i === 0 ? 0x58 : v)))), "bad magic is rejected");
  ok(thrown(() => readGGUF(Uint8Array.from(file, (v, i) => (i === 4 ? 2 : v)))), "version 2 is rejected");
  ok(thrown(() => readGGUF(file.slice(0, 40))), "truncated header is rejected");
  ok(thrown(() => readGGUF(Uint8Array.from(file, (v, i) => (i >= 16 && i < 24 ? 0xff : v)))), "absurd metadata count is rejected");
  ok(thrown(() => writeGGUF({ kv: [["k", "array", []]] })), "unsupported metadata type is refused on write");
}

// generators
{
  eq(Array.from(tensor("gaussian", 3).slice(0, 4)), Array.from(tensor("gaussian", 3).slice(0, 4)), "same seed, same tensor");
  ok(Array.from(tensor("gaussian", 3)).some((v, i) => v !== tensor("gaussian", 4)[i]), "different seed, different tensor");
  for (const fam of Object.keys(FAMILIES)) { const t = tensor(fam, 1); ok(t.length === ROWS * COLS && t.every(Number.isFinite), `${fam} tensor has the right size and is finite`); }
  const cols = outlierColumns(13), t = tensor("outlier", 13, { outlier: 64 });
  eq(cols.size, 10, "1% of 1024 columns are outliers");
  let inE = 0, outE = 0, nin = 0, nout = 0; for (let i = 0; i < t.length; i++) { if (cols.has(i % COLS)) { inE += t[i] ** 2; nin++; } else { outE += t[i] ** 2; nout++; } }
  ok(Math.sqrt(inE / nin) > 40 * Math.sqrt(outE / nout), "outlier columns are about 64 times larger");
  const off = tensor("offset", 1); close(off.reduce((a, b) => a + b, 0) / off.length, 1, "offset tensor has mean 1", 0.01);
}
// scores
{
  const a = new Float32Array([3, 4]); close(Q.nrmse(a, new Float32Array([3, 4])), 0, "zero error"); close(Q.nrmse(a, new Float32Array([0, 0])), 1, "error of zero equals the signal");
  close(Q.sqnr(0.1), 20, "SQNR of 10% is 20 dB");
  for (const fam of E.FAMILY_NAMES) { const s = ["f16", "q8_0", "q5_0", "q4_1", "q4_0", "q4_tensor"].map((f) => E.score(fam, f).nrmse); ok(s[0] < s[1] && s[1] < s[2] && s[2] < s[4] && s[4] < s[5], `${fam}: error rises as bits fall (f16, q8_0, q5_0, q4_0, q4_tensor)`); }
}
console.log(failed ? `unit: ${failed} FAILURES` : "unit: all pass");
process.exit(failed ? 1 : 0);
