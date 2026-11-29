// Every number in the README and the Results tab comes from here.
import { FORMATS, GGML_TYPE, blockSweep, roundTrip, nrmse, sqnr } from "./quant.js";
import { writeGGUF, readGGUF, hexdump } from "./gguf.js";
import { tensor, vectors, outlierColumns, FAMILIES, DEV, HELD, ROWS, COLS } from "./gen.js";

export { DEV, HELD, FAMILIES, FORMATS };
export const FAMILY_NAMES = [...DEV, ...HELD];
export const FORMAT_NAMES = Object.keys(FORMATS);
const SEED = { gaussian: 11, heavy: 12, outlier: 13, rowscale: 21, sparse: 22, offset: 23 };
const r3 = (x) => Math.round(x * 1000) / 1000, r2 = (x) => Math.round(x * 100) / 100, r4 = (x) => Math.round(x * 10000) / 10000;
const cache = new Map();
const memo = (k, f) => { if (!cache.has(k)) cache.set(k, f()); return cache.get(k); };
export const tens = (family, seed = SEED[family], opts = {}) => memo(`t${family}${seed}${JSON.stringify(opts)}`, () => tensor(family, seed, opts));
const fmtOf = (name) => FORMATS[name] || blockSweep(+name.split("/b")[1]);
export function quantized(family, format, seed = SEED[family], opts = {}) {
  return memo(`q${family}${format}${seed}${JSON.stringify(opts)}`, () => { const x = tens(family, seed, opts), f = fmtOf(format), { bytes, y } = roundTrip(f, x); return { x, y, bytes, f }; });
}
export function score(family, format, seed, opts) { const { x, y, bytes } = quantized(family, format, seed, opts); const e = nrmse(x, y); return { nrmse: e, sqnr: sqnr(e), bpw: (bytes.length * 8) / x.length, bytes: bytes.length }; }

// matrix-vector product error: y = W x for eight random x. With act = true the activations are quantized to q8_0 first.
export function matvec(family, format, act) {
  return memo(`m${family}${format}${act}`, () => {
    const { x: W, y: Wq } = quantized(family, format), xs = vectors(77), q8 = FORMATS.q8_0; let e = 0, s = 0;
    for (const v of xs) {
      const a = act ? q8.decode(q8.encode(v), COLS) : v;
      for (let i = 0; i < ROWS; i++) { let t = 0, u = 0; for (let j = 0; j < COLS; j++) { t += W[i * COLS + j] * v[j]; u += Wq[i * COLS + j] * a[j]; } e += (t - u) ** 2; s += t * t; }
    }
    return Math.sqrt(e / s);
  });
}
const pctf = (x) => `${r2(x * 100)}%`;

// 1. every format on every family
export function formatTable() {
  const rows = [];
  for (const fam of FAMILY_NAMES) for (const f of FORMAT_NAMES) { const s = score(fam, f); rows.push([FAMILIES[fam].set === "dev" ? "Dev" : "Held-out", fam, f, r2(s.bpw), pctf(s.nrmse), r2(s.sqnr)]); }
  return rows;
}
// 2. the winner at 4.5 bits per weight
export function equalBitsTable() {
  return FAMILY_NAMES.map((fam) => { const a = score(fam, "q4_0").nrmse, k = score(fam, "q4_K").nrmse, m = score(fam, "q4_1").nrmse; return [fam, pctf(a), pctf(k), r2(k / a), pctf(m)]; });
}
// 3. outlier columns
export const OUTLIER = [1, 4, 16, 64];
export function outlierTable() {
  const rows = [];
  const cols = outlierColumns(13);
  for (const m of OUTLIER) for (const f of ["q8_0", "q4_0", "q4_1", "q4_K", "q4_tensor"]) {
    const { x, y } = quantized("outlier", f, 13, { outlier: m }); let e = 0, t = 0;
    for (let i = 0; i < x.length; i++) if (!cols.has(i % COLS)) { e += (x[i] - y[i]) ** 2; t += x[i] ** 2; }
    rows.push([m, f, pctf(score("outlier", f, 13, { outlier: m }).nrmse), pctf(Math.sqrt(e / t))]);
  }
  return rows;
}
// 4. block size, symmetric 4-bit
export const SWEEP = [8, 16, 32, 64, 128, 256];
export function blockTable() {
  const rows = [];
  for (const fam of ["gaussian", "outlier"]) { for (const bs of SWEEP) { const s = score(fam, `q4_0/b${bs}`); rows.push([fam, bs, r3(s.bpw), pctf(s.nrmse)]); } const t = score(fam, "q4_tensor"); rows.push([fam, "whole tensor", r3(t.bpw), pctf(t.nrmse)]); }
  return rows;
}
// 5. error of a matrix-vector product
export function matvecTable() {
  const rows = [];
  for (const fam of FAMILY_NAMES) for (const f of ["q8_0", "q4_K", "q4_0"]) rows.push([fam, f, pctf(matvec(fam, f, false)), pctf(matvec(fam, f, true))]);
  return rows;
}
// 6. q4_K against q4_0 on ten seeds
export function seedTable(n = 10) {
  return FAMILY_NAMES.map((fam) => {
    const rs = []; for (let i = 0; i < n; i++) { const sd = 5000 + i * 37; rs.push(score(fam, "q4_K", sd).nrmse / score(fam, "q4_0", sd).nrmse); }
    rs.sort((a, b) => a - b); return [fam, r2(rs[0]), r2(rs[Math.floor(n / 2)]), r2(rs[n - 1])];
  });
}
// playground: per-block error profile for the first row
export function blockProfile(family, format, outlier = 20) {
  const { x, y } = quantized(family, format, SEED[family], { outlier }), B = 32, out = [];
  for (let b = 0; b < COLS / B; b++) { let e = 0, s = 0; for (let i = 0; i < B; i++) { const d = x[b * B + i] - y[b * B + i]; e += d * d; s += x[b * B + i] ** 2; } out.push(Math.sqrt(e / s)); }
  return out;
}

// playground helpers
export function ggufFor(family, format, outlier = 20) {
  if (!(format in GGML_TYPE)) return null;
  const { bytes } = quantized(family, format, SEED[family], { outlier });
  const file = writeGGUF({ kv: [["general.architecture", "string", "nibble-demo"], ["general.name", "string", `${family}-${format}`]], tensors: [{ name: "blk.0.weight", dims: [COLS, ROWS], type: GGML_TYPE[format], data: bytes }] });
  const info = readGGUF(file);
  return { file, info, dump: hexdump(file, 112), size: file.length };
}
export function sampleRow(family, format, outlier = 20, n = 12) {
  const { x, y } = quantized(family, format, SEED[family], { outlier });
  return Array.from({ length: n }, (_, i) => [x[i], y[i]]);
}
export function matvecChip(family, format) { return pctf(matvec(family, format, false)); }
