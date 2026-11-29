// Synthetic weight tensors (rows x cols, cols a multiple of 256). Nothing here is a real model.
import { rng } from "./rng.js";
export const ROWS = 64, COLS = 1024;
const normal = (r) => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

export const FAMILIES = {
  // dev
  gaussian: { set: "dev", note: "N(0, 0.02)", make: (r) => 0.02 * normal(r) },
  heavy: { set: "dev", note: "Student t, 3 degrees of freedom, scaled", make: (r) => { const z = normal(r), c = normal(r) ** 2 + normal(r) ** 2 + normal(r) ** 2; return (0.012 * z) / Math.sqrt(c / 3); } },
  outlier: { set: "dev", note: "N(0, 0.02), 1% of columns scaled up", make: null },
  // held-out
  rowscale: { set: "held", note: "each row has its own scale, log-normal", make: null },
  sparse: { set: "held", note: "40% of weights are 20 times smaller", make: (r) => (r() < 0.4 ? 0.001 : 0.02) * normal(r) },
  offset: { set: "held", note: "N(1, 0.1), like a norm layer's gains", make: (r) => 1 + 0.1 * normal(r) },
};
export const DEV = Object.keys(FAMILIES).filter((k) => FAMILIES[k].set === "dev"), HELD = Object.keys(FAMILIES).filter((k) => FAMILIES[k].set === "held");

// the columns that outlier tensors scale up (same draws as tensor() makes first)
export function outlierColumns(seed) { const r = rng(seed), cols = new Set(); while (cols.size < Math.round(COLS * 0.01)) cols.add(Math.floor(r() * COLS)); return cols; }

export function tensor(family, seed, opts = {}) {
  const r = rng(seed), n = ROWS * COLS, w = new Float32Array(n), f = FAMILIES[family], mult = opts.outlier ?? 20;
  if (family === "outlier") {
    const cols = outlierColumns(seed);
    for (let i = 0; i < n; i++) w[i] = 0.02 * normal(r) * (cols.has(i % COLS) ? mult : 1);
  } else if (family === "rowscale") {
    for (let i = 0; i < ROWS; i++) { const s = 0.02 * Math.exp(0.8 * normal(r)); for (let j = 0; j < COLS; j++) w[i * COLS + j] = s * normal(r); }
  } else for (let i = 0; i < n; i++) w[i] = f.make(r);
  return w;
}
export function vectors(seed, count = 8) { const r = rng(seed); return Array.from({ length: count }, () => Float32Array.from({ length: COLS }, () => normal(r))); }
