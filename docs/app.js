import * as E from "./eval.js";

const $ = (sel) => document.querySelector(sel);
function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) { if (k === "text") el.textContent = v; else el.setAttribute(k, v); }
  for (const kid of kids.flat(9)) if (kid !== null && kid !== undefined) el.append(kid);
  return el;
}
function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); }
function into(sel, ...kids) { const el = $(sel); clear(el); el.append(...kids.flat(9).filter((k) => k !== null && k !== undefined)); return el; }

// ---------- playground ----------
const S = { f: "outlier", q: "q4_0", o: 20 };
const PICK = { f: E.FAMILY_NAMES, q: E.FORMAT_NAMES, o: [1, 4, 16, 20, 64] };
const IDS = { f: "#f-select", q: "#q-select", o: "#o-select" };
const LABEL = { f: (v) => `tensor: ${v} (${E.DEV.includes(v) ? "dev" : "held-out"})`, q: (v) => `format: ${v}`, o: (v) => `outlier columns x${v}` };
function initPlay() {
  for (const k of Object.keys(PICK)) {
    const el = $(IDS[k]);
    for (const v of PICK[k]) el.append(h("option", { value: String(v), text: LABEL[k](v) }));
    el.addEventListener("change", () => { S[k] = k === "o" ? +el.value : el.value; draw(); setHash(); });
  }
}
const pc = (x) => `${(Math.round(x * 10000) / 100).toFixed(2)}%`;
function draw() {
  for (const k of Object.keys(IDS)) $(IDS[k]).value = String(S[k]);
  const sc = E.score(S.f, S.q, undefined, { outlier: S.o }), prof = E.blockProfile(S.f, S.q, S.o), top = Math.max(0.05, ...prof);
  const bars = prof.map((e, i) => `block ${String(i).padStart(2)}  [${"#".repeat(Math.round((e / top) * 40)).padEnd(40, ".")}] ${pc(e)}`);
  const row = E.sampleRow(S.f, S.q, S.o).map(([a, b], i) => `  w${String(i).padStart(2)}  ${a.toFixed(5).padStart(9)}  ->  ${b.toFixed(5).padStart(9)}   error ${(b - a).toFixed(5).padStart(9)}`);
  const g = E.ggufFor(S.f, S.q, S.o);
  const out = [`${S.f} tensor${S.f === "outlier" ? ` (outlier columns x${S.o})` : ""}, ${S.q}`, "", ...bars, `(bar scale: full width is ${pc(top)} relative error)`, "", "first 12 weights, original -> stored:", ...row, "",
    g ? `GGUF header (first 112 bytes of ${g.size} byte file; tensor ${g.info.tensors[0].name}, dims ${g.info.tensors[0].dims.join(" x ")}, type ${g.info.tensors[0].type}, data starts at byte ${g.info.dataStart}):\n${g.dump}` : "GGUF header: not available, this scheme is not a ggml tensor type.",
    g ? "(container follows ggml's gguf.md; the payload bit order is this project's own)" : ""];
  into("#trace", document.createTextNode(out.join("\n")));
  into("#status", ...[["bits per weight", Math.round(sc.bpw * 1000) / 1000], ["relative error", pc(sc.nrmse)], ["SQNR dB", Math.round(sc.sqnr * 100) / 100], ["bytes", sc.bytes], ["matvec error", E.matvecChip(S.f, S.q)]].map(([k, x]) => h("span", { class: "chip", text: `${k} ${x}` })));
}

// ---------- results ----------
function results() {
  const table = (title, head, rows, note) => [h("h2", { text: title }), h("div", { class: "table-scroll" }, h("table", {}, h("thead", {}, h("tr", {}, head.map((t) => h("th", { text: t })))), h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c) => h("td", { text: String(c) }))))))), note ? h("p", { class: "fine", text: note }) : null];
  const out = [];
  out.push(...table("1. Every format on every tensor", ["Set", "Tensor", "Format", "Bits per weight", "Relative error", "SQNR dB"], E.formatTable(),
    "Error falls as bits rise on every tensor. Against the gaussian tensor, q4_0 loses 3.4 dB of SQNR on the heavy-tailed tensor and 4.7 dB on the outlier tensor; q8_0 loses 4.2 and 6.4 dB."));
  out.push(...table("2. The two 4.5-bit formats side by side", ["Tensor", "q4_0 error", "q4_K error", "q4_K / q4_0", "q4_1 error (5.0 bits)"], E.equalBitsTable(),
    "q4_K costs the same 4.5 bits as q4_0 and is better on five of six tensors. On the sparse tensor it is 3% worse. On the offset tensor q4_1 is far better than both, because q4_K's minimum cannot be above zero as the layout is read here."));
  out.push(...table("3. Outlier columns (1% of columns scaled up)", ["Outlier size", "Format", "Error, all weights", "Error, ordinary weights only"], E.outlierTable(),
    "Total error is measured against total energy, so a huge outlier makes the denominator large and the number looks better. The last column drops the outlier columns: that is the damage to everything else."));
  out.push(...table("4. Block size (symmetric 4-bit)", ["Tensor", "Block size", "Bits per weight", "Relative error"], E.blockTable(),
    "Halving the block size costs more bits and buys less error each time; with outliers the gain is larger."));
  out.push(...table("5. Error of a matrix-vector product", ["Tensor", "Weights", "Weights only", "Weights and q8_0 activations"], E.matvecTable(),
    "Quantizing the input to q8_0 as well adds little next to a 4-bit weight error."));
  out.push(...table("6. q4_K against q4_0 on ten seeds", ["Tensor", "Lowest ratio", "Median", "Highest"], E.seedTable(),
    "A ratio below 1 means q4_K has less error."));
  into("#results-grid", out);
}

// ---------- routing: #play/<tensor>/<format>/<outlier> ----------
function setHash() { if (!location.hash || location.hash.startsWith("#play")) history.replaceState(null, "", `#play/${S.f}/${S.q}/${S.o}`); }
function parse(hash) {
  const [tab, ...p] = hash.slice(1).split("/");
  if (tab !== "play") return;
  ["f", "q", "o"].forEach((k, i) => { const v = p[i]; if (v !== undefined && PICK[k].map(String).includes(v)) S[k] = k === "o" ? +v : v; });
}
let built = false;
function route() {
  const name = ["play", "results", "method"].includes(location.hash.slice(1).split("/")[0]) ? location.hash.slice(1).split("/")[0] : "play";
  if (name === "play") { parse(location.hash); draw(); }
  if (name === "results" && !built) { built = true; results(); }
  for (const a of document.querySelectorAll("nav .tab")) a.classList.toggle("on", a.dataset.tab === name);
  for (const s of document.querySelectorAll(".panel")) s.classList.toggle("hidden", s.id !== `tab-${name}`);
}
initPlay();
route();
addEventListener("hashchange", route);
