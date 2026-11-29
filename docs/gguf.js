// A minimal GGUF v3 writer and reader for the container layout in ggml's docs/gguf.md:
// magic "GGUF", version u32, tensor_count u64, metadata_kv_count u64, key/value pairs, tensor infos, padding to the alignment, tensor data.
const T = { u32: 4, f32: 6, bool: 7, string: 8, u64: 10 };
const enc = new TextEncoder(), dec = new TextDecoder();
const align = (n, a) => n + ((a - (n % a)) % a);

export function writeGGUF({ kv = [], tensors = [], alignment = 32 }) {
  const parts = []; let len = 0;
  const push = (u8) => { parts.push(u8); len += u8.length; };
  const num = (size, set) => { const b = new Uint8Array(size); set(new DataView(b.buffer)); push(b); };
  const u32 = (v) => num(4, (d) => d.setUint32(0, v, true)), u64 = (v) => num(8, (d) => d.setBigUint64(0, BigInt(v), true));
  const str = (s) => { const b = enc.encode(s); u64(b.length); push(b); };
  push(enc.encode("GGUF")); u32(3); u64(tensors.length); u64(kv.length + 1);
  const all = [...kv, ["general.alignment", "u32", alignment]];
  for (const [k, t, v] of all) {
    str(k); u32(T[t]);
    if (t === "u32") u32(v); else if (t === "u64") u64(v); else if (t === "f32") num(4, (d) => d.setFloat32(0, v, true));
    else if (t === "bool") push(Uint8Array.of(v ? 1 : 0)); else if (t === "string") str(v); else throw new Error("unsupported metadata type " + t);
  }
  let off = 0; const offs = [];
  for (const t of tensors) { offs.push(off); off = align(off + t.data.length, alignment); }
  tensors.forEach((t, i) => { str(t.name); u32(t.dims.length); for (const d of t.dims) u64(d); u32(t.type); u64(offs[i]); });
  push(new Uint8Array(align(len, alignment) - len));
  tensors.forEach((t, i) => { push(t.data); push(new Uint8Array(align(offs[i] + t.data.length, alignment) - (offs[i] + t.data.length))); });
  const out = new Uint8Array(len); let p = 0; for (const b of parts) { out.set(b, p); p += b.length; }
  return out;
}

export function readGGUF(buf) {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength); let p = 0;
  const need = (n) => { if (p + n > buf.length) throw new Error("truncated GGUF"); };
  const u32 = () => { need(4); const v = dv.getUint32(p, true); p += 4; return v; };
  const u64 = () => { need(8); const v = Number(dv.getBigUint64(p, true)); p += 8; return v; };
  const str = () => { const n = u64(); need(n); const s = dec.decode(buf.subarray(p, p + n)); p += n; return s; };
  need(4); if (dec.decode(buf.subarray(0, 4)) !== "GGUF") throw new Error("bad magic"); p = 4;
  const version = u32(); if (version !== 3) throw new Error("unsupported version " + version);
  const nt = u64(), nkv = u64(), kv = {}, tensors = [];
  if (nt > 1e5 || nkv > 1e5) throw new Error("implausible counts");
  for (let i = 0; i < nkv; i++) {
    const k = str(), t = u32(); let v;
    if (t === T.u32) v = u32(); else if (t === T.u64) v = u64(); else if (t === T.f32) { need(4); v = dv.getFloat32(p, true); p += 4; }
    else if (t === T.bool) { need(1); v = buf[p++] === 1; } else if (t === T.string) v = str(); else throw new Error("unsupported metadata type " + t);
    kv[k] = v;
  }
  for (let i = 0; i < nt; i++) { const name = str(), nd = u32(); if (nd > 8) throw new Error("too many dims"); const dims = []; for (let j = 0; j < nd; j++) dims.push(u64()); const type = u32(), offset = u64(); tensors.push({ name, dims, type, offset }); }
  const alignment = kv["general.alignment"] || 32, dataStart = align(p, alignment);
  return { version, kv, tensors, alignment, dataStart, headerEnd: p };
}
export function hexdump(buf, n = 96) {
  const rows = [];
  for (let i = 0; i < Math.min(n, buf.length); i += 16) { const b = [...buf.subarray(i, Math.min(i + 16, buf.length, n))]; rows.push(i.toString(16).padStart(4, "0") + "  " + b.map((x) => x.toString(16).padStart(2, "0")).join(" ").padEnd(47) + "  " + b.map((x) => (x >= 32 && x < 127 ? String.fromCharCode(x) : ".")).join("")); }
  return rows.join("\n");
}
