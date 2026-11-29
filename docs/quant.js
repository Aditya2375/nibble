// Block quantization in the style of GGML's formats, written from the published block layouts
// (sizes: Q8_0 34 B per 32, Q5_0 22 B per 32, Q4_1 20 B per 32, Q4_0 18 B per 32, Q4_K 144 B per 256).
// The bit packing inside a block is this project's own and is NOT guaranteed to match llama.cpp's.

// ---------- half precision ----------
export function f16(x) {
  if (x === 0 || !Number.isFinite(x)) return x === 0 ? 0 : Math.sign(x) * 65504;
  const s = Math.sign(x), a = Math.abs(x);
  if (a >= 65520) return s * 65504;
  let e = Math.floor(Math.log2(a));
  if (2 ** e > a) e--; else if (2 ** (e + 1) <= a) e++;
  const step = e < -14 ? 2 ** -24 : 2 ** (e - 10);
  const r = a / step, fl = Math.floor(r), d = r - fl;
  const n = d > 0.5 || (d === 0.5 && fl % 2 === 1) ? fl + 1 : fl;
  return s * n * step;
}
export function f16bits(x) { // x must already be exactly representable (output of f16)
  if (x === 0) return Object.is(x, -0) ? 0x8000 : 0;
  const s = x < 0 ? 0x8000 : 0, a = Math.abs(x);
  if (a < 2 ** -14) return s | Math.round(a / 2 ** -24);
  let e = Math.floor(Math.log2(a)); if (2 ** e > a) e--; else if (2 ** (e + 1) <= a) e++;
  return s | ((e + 15) << 10) | Math.round((a / 2 ** e - 1) * 1024);
}
export function bitsf16(b) {
  const s = b & 0x8000 ? -1 : 1, e = (b >> 10) & 31, m = b & 1023;
  if (e === 0) return s * m * 2 ** -24;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

// ---------- little bit writer / reader (LSB first) ----------
class BitW { constructor(n) { this.b = new Uint8Array(n); this.p = 0; } put(v, bits) { for (let i = 0; i < bits; i++, this.p++) if ((v >> i) & 1) this.b[this.p >> 3] |= 1 << (this.p & 7); } }
class BitR { constructor(b, p = 0) { this.b = b; this.p = p * 8; } get(bits) { let v = 0; for (let i = 0; i < bits; i++, this.p++) v |= ((this.b[this.p >> 3] >> (this.p & 7)) & 1) << i; return v; } }
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const rnd = (x) => Math.round(x); // ties away from zero for positives, like C roundf for the values used here

// ---------- symmetric blocks (Q8_0, Q5_0, Q4_0 and the block-size sweep) ----------
// d = (signed element with the largest magnitude) / -2^(bits-1); q = round(x / d) + 2^(bits-1)
function symmetric(bits, bs, name, perTensor = false) {
  const half = 1 << (bits - 1), top = (1 << bits) - 1;
  const bytesFor = (n) => 2 + Math.ceil(((perTensor ? n : bs) * bits) / 8);
  return {
    name, bits, bs, perTensor, kind: "symmetric",
    bytes: (n) => (perTensor ? bytesFor(n) : (n / bs) * bytesFor(bs)),
    bpw: (n) => (8 * (perTensor ? bytesFor(n) : (n / bs) * bytesFor(bs))) / n,
    encode(x) {
      const B = perTensor ? x.length : bs, nb = x.length / B, per = bytesFor(B), out = new Uint8Array(nb * per);
      for (let b = 0; b < nb; b++) {
        let amax = 0, mx = 0;
        for (let i = 0; i < B; i++) { const v = x[b * B + i]; if (Math.abs(v) > amax) { amax = Math.abs(v); mx = v; } }
        const d = f16(mx / -half), id = d ? 1 / d : 0, w = new BitW(per);
        w.put(f16bits(d), 16);
        for (let i = 0; i < B; i++) w.put(clamp(rnd(x[b * B + i] * id) + half, 0, top), bits);
        out.set(w.b, b * per);
      }
      return out;
    },
    decode(buf, n) {
      const B = perTensor ? n : bs, nb = n / B, per = bytesFor(B), y = new Float32Array(n);
      for (let b = 0; b < nb; b++) { const r = new BitR(buf, b * per), d = bitsf16(r.get(16)); for (let i = 0; i < B; i++) y[b * B + i] = d * (r.get(bits) - half); }
      return y;
    },
  };
}
// Q8_0 uses d = amax / 127 and signed values, as in the layout (int8 quants).
const q8_0 = {
  name: "q8_0", bits: 8, bs: 32, kind: "q8",
  bytes: (n) => (n / 32) * 34, bpw: () => 8.5,
  encode(x) {
    const nb = x.length / 32, out = new Uint8Array(nb * 34), dv = new DataView(out.buffer);
    for (let b = 0; b < nb; b++) {
      let amax = 0; for (let i = 0; i < 32; i++) amax = Math.max(amax, Math.abs(x[b * 32 + i]));
      const d = f16(amax / 127), id = d ? 1 / d : 0;
      dv.setUint16(b * 34, f16bits(d), true);
      for (let i = 0; i < 32; i++) dv.setInt8(b * 34 + 2 + i, clamp(rnd(x[b * 32 + i] * id), -127, 127));
    }
    return out;
  },
  decode(buf, n) {
    const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength), y = new Float32Array(n);
    for (let b = 0; b < n / 32; b++) { const d = bitsf16(dv.getUint16(b * 34, true)); for (let i = 0; i < 32; i++) y[b * 32 + i] = d * dv.getInt8(b * 34 + 2 + i); }
    return y;
  },
};

// ---------- affine blocks (Q4_1): x = d * q + m ----------
const q4_1 = {
  name: "q4_1", bits: 4, bs: 32, kind: "affine",
  bytes: (n) => (n / 32) * 20, bpw: () => 5,
  encode(x) {
    const nb = x.length / 32, out = new Uint8Array(nb * 20);
    for (let b = 0; b < nb; b++) {
      let lo = Infinity, hi = -Infinity; for (let i = 0; i < 32; i++) { lo = Math.min(lo, x[b * 32 + i]); hi = Math.max(hi, x[b * 32 + i]); }
      const d = f16((hi - lo) / 15), m = f16(lo), id = d ? 1 / d : 0, w = new BitW(20);
      w.put(f16bits(d), 16); w.put(f16bits(m), 16);
      for (let i = 0; i < 32; i++) w.put(clamp(rnd((x[b * 32 + i] - m) * id), 0, 15), 4);
      out.set(w.b, b * 20);
    }
    return out;
  },
  decode(buf, n) {
    const y = new Float32Array(n);
    for (let b = 0; b < n / 32; b++) { const r = new BitR(buf, b * 20), d = bitsf16(r.get(16)), m = bitsf16(r.get(16)); for (let i = 0; i < 32; i++) y[b * 32 + i] = d * r.get(4) + m; }
    return y;
  },
};

// ---------- super-blocks (Q4_K style) ----------
// 256 weights = 8 sub-blocks of 32. Each sub-block has x = s * q - m with q in 0..15; the 8 scales s and 8 mins m
// are stored as 6-bit integers times two half-precision super-block factors d and dmin. 4 + 12 + 128 = 144 bytes.
const q4_K = {
  name: "q4_K", bits: 4, bs: 256, kind: "super",
  bytes: (n) => (n / 256) * 144, bpw: () => 4.5,
  encode(x) {
    const nb = x.length / 256, out = new Uint8Array(nb * 144);
    for (let b = 0; b < nb; b++) {
      const sc = new Array(8), mn = new Array(8);
      for (let j = 0; j < 8; j++) {
        let lo = 0, hi = -Infinity; // the minimum is clipped at 0 so that m >= 0
        for (let i = 0; i < 32; i++) { const v = x[b * 256 + j * 32 + i]; lo = Math.min(lo, v); hi = Math.max(hi, v); }
        hi = Math.max(hi, lo); sc[j] = (hi - lo) / 15; mn[j] = -lo;
      }
      const d = f16(Math.max(...sc) / 63), dmin = f16(Math.max(...mn) / 63);
      const qs = sc.map((v) => (d ? clamp(rnd(v / d), 0, 63) : 0)), qm = mn.map((v) => (dmin ? clamp(rnd(v / dmin), 0, 63) : 0));
      const w = new BitW(144); w.put(f16bits(d), 16); w.put(f16bits(dmin), 16);
      for (let j = 0; j < 8; j++) w.put(qs[j], 6);
      for (let j = 0; j < 8; j++) w.put(qm[j], 6);
      for (let j = 0; j < 8; j++) {
        const s = d * qs[j], m = dmin * qm[j], is = s ? 1 / s : 0;
        for (let i = 0; i < 32; i++) w.put(clamp(rnd((x[b * 256 + j * 32 + i] + m) * is), 0, 15), 4);
      }
      out.set(w.b, b * 144);
    }
    return out;
  },
  decode(buf, n) {
    const y = new Float32Array(n);
    for (let b = 0; b < n / 256; b++) {
      const r = new BitR(buf, b * 144), d = bitsf16(r.get(16)), dmin = bitsf16(r.get(16)), qs = [], qm = [];
      for (let j = 0; j < 8; j++) qs.push(r.get(6)); for (let j = 0; j < 8; j++) qm.push(r.get(6));
      for (let j = 0; j < 8; j++) for (let i = 0; i < 32; i++) y[b * 256 + j * 32 + i] = d * qs[j] * r.get(4) - dmin * qm[j];
    }
    return y;
  },
};

const f16fmt = {
  name: "f16", bits: 16, bs: 1, kind: "float",
  bytes: (n) => n * 2, bpw: () => 16,
  encode(x) { const o = new Uint8Array(x.length * 2), dv = new DataView(o.buffer); x.forEach((v, i) => dv.setUint16(i * 2, f16bits(f16(v)), true)); return o; },
  decode(buf, n) { const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength), y = new Float32Array(n); for (let i = 0; i < n; i++) y[i] = bitsf16(dv.getUint16(i * 2, true)); return y; },
};

export const FORMATS = {
  f16: f16fmt, q8_0, q5_0: symmetric(5, 32, "q5_0"), q4_1, q4_K, q4_0: symmetric(4, 32, "q4_0"),
  q4_tensor: symmetric(4, 0, "q4_tensor", true),
};
export const GGML_TYPE = { f32: 0, f16: 1, q4_0: 2, q4_1: 3, q5_0: 6, q8_0: 8, q4_K: 12 };
export const blockSweep = (bs) => symmetric(4, bs, `q4_0/b${bs}`);

export function roundTrip(fmt, x) { const bytes = fmt.encode(x); return { bytes, y: fmt.decode(bytes, x.length) }; }
export function nrmse(x, y) { let e = 0, s = 0; for (let i = 0; i < x.length; i++) { const d = x[i] - y[i]; e += d * d; s += x[i] * x[i]; } return Math.sqrt(e / s); }
export const sqnr = (r) => -20 * Math.log10(r);
