import * as E from "../docs/eval.js";
// browser end-to-end: serve docs/, drive the real page, assert the engine runs in-browser
// and the interactive flows work. needs @playwright/test.
import { createServer } from "node:http";
import { readFileSync } from "node:fs";
import { join, extname } from "node:path";
import { chromium } from "@playwright/test";

const root = new URL("..", import.meta.url).pathname;
const docs = join(root, "docs");
const MIME = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml" };
const server = createServer((req, res) => {
  const path = join(docs, req.url === "/" ? "index.html" : decodeURIComponent(req.url.split("?")[0]));
  let body;
  try { body = readFileSync(path); } catch { res.writeHead(404); res.end("nope"); return; }
  res.writeHead(200, { "content-type": MIME[extname(path)] || "application/octet-stream" });
  res.end(body);
});
await new Promise((r) => server.listen(0, r));
const base = `http://127.0.0.1:${server.address().port}/`;

let failed = 0;
function ok(cond, name) { if (cond) console.log("ok - " + name); else { failed++; console.error("FAIL " + name); } }

const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto(base);
  await page.waitForSelector("#trace");
  const TR = () => page.textContent("#trace"), ST = () => page.textContent("#status");
  const chip = async (k) => { const all = await page.$$eval("#status .chip", (e) => e.map((x) => x.textContent)); const t = all.find((x) => x.startsWith(k + " ")); return t ? t.slice(k.length + 1) : null; };
  ok(errors.length === 0, "page loads with no JS errors" + (errors.length ? ": " + errors[0] : ""));
  ok(!/null|undefined|NaN/.test((await TR()) + (await ST())), "no stray null or undefined on the playground");
  const pc = (x) => `${(Math.round(x * 10000) / 100).toFixed(2)}%`;
  const same = async (f, q, o, name) => {
    await page.selectOption("#f-select", f); await page.selectOption("#q-select", q); await page.selectOption("#o-select", String(o));
    const s = E.score(f, q, undefined, { outlier: o });
    ok((await chip("bits per weight")) === String(Math.round(s.bpw * 1000) / 1000) && (await chip("relative error")) === pc(s.nrmse) && (await chip("bytes")) === String(s.bytes) && (await chip("matvec error")) === E.matvecChip(f, q), name + ": status equals Node " + (await ST()));
  };
  await same("outlier", "q4_0", 20, "outlier q4_0");
  ok((await TR()).includes("GGUF header") && (await TR()).includes("47 47 55 46 03 00 00 00"), "GGUF magic and version shown in the hex dump");
  const g = E.ggufFor("outlier", "q4_0", 20); ok((await TR()).includes(`of ${g.size} byte file`) && (await TR()).includes(`data starts at byte ${g.info.dataStart}`), "file size and data start equal Node");
  await same("outlier", "q4_K", 20, "outlier q4_K");
  await same("offset", "q4_1", 20, "offset q4_1");
  await same("gaussian", "q8_0", 20, "gaussian q8_0");
  await same("heavy", "f16", 20, "heavy f16");
  await same("sparse", "q4_tensor", 20, "sparse q4_tensor");
  ok((await TR()).includes("not a ggml tensor type"), "per-tensor scheme says it has no GGUF type");
  await same("outlier", "q4_0", 64, "outlier x64");
  const e1 = await chip("relative error"); await page.selectOption("#q-select", "q8_0"); ok(parseFloat(await chip("relative error")) < parseFloat(e1) / 3, "q8_0 is far better than q4_0 under big outliers");
  ok((await page.$$eval("#trace *", (e) => e.length)) === 0, "the view has no child elements (all text)");
  ok((await TR()).split("\n").filter((l) => l.startsWith("block")).length === 32, "32 block rows");

  await page.click('[data-tab="results"]');
  await page.waitForSelector("#results-grid table", { timeout: 60000 });
  ok((await page.$$eval("#results-grid table", (t) => t.length)) === 6, "results lists six tables");
  ok(!/null|undefined|NaN/.test(await page.textContent("#results-grid")), "results contain no null, undefined or NaN");
  const rows = await page.$$eval("#results-grid table", (t) => t.map((x) => [...x.querySelectorAll("tbody tr")].map((r) => [...r.children].map((c) => c.textContent))));
  ["formatTable", "equalBitsTable", "outlierTable", "blockTable", "matvecTable", "seedTable"].forEach((n, i) => {
    const want = E[n]().map((r) => r.map(String));
    ok(JSON.stringify(rows[i]) === JSON.stringify(want), `table ${i + 1} equals Node (all ${want.length} rows)`);
  });

  const d = await browser.newPage();
  await d.goto(base + "#play/offset/q4_K/64"); await d.waitForSelector("#trace");
  const vals = await d.evaluate(() => ["f", "q", "o"].map((k) => document.querySelector(`#${k}-select`).value));
  ok(JSON.stringify(vals) === JSON.stringify(["offset", "q4_K", "64"]), "deep link selects all controls: " + vals);
  await d.close();
  const f = await browser.newPage();
  await f.goto(base + "#play/zzz/nope/9"); await f.waitForSelector("#trace");
  const fv = await f.evaluate(() => ["f", "q", "o"].map((k) => document.querySelector(`#${k}-select`).value));
  ok(JSON.stringify(fv) === JSON.stringify(["outlier", "q4_0", "20"]) && !/zzz/.test(await f.textContent("#trace")), "unknown deep-link values fall back to defaults: " + fv);
  await f.close();

  // cold loads: a fresh page opened directly on each route
  for (const [hash, tab, sel] of [["#results", "results", "#results-grid table"], ["#method", "method", "#tab-method dl"], ["#play/offset/q4_K/64", "play", "#trace"]]) {
    const c = await browser.newPage(); const errs = []; c.on("pageerror", (e) => errs.push(String(e)));
    await c.goto(base + hash); await c.waitForSelector(sel, { timeout: 60000 });
    const on = await c.$eval("nav .tab.on", (e) => e.dataset.tab), vis = await c.$$eval(".panel", (p) => p.filter((x) => !x.classList.contains("hidden")).map((x) => x.id));
    ok(on === tab && JSON.stringify(vis) === JSON.stringify(["tab-" + tab]) && errs.length === 0, `cold load of ${hash} shows only the ${tab} tab: ${on} ${vis}`);
    if (tab === "results") ok((await c.$$eval("#results-grid table", (t) => t.length)) === 6, "cold #results builds six tables");
    await c.close();
  }

  // cold deep links must land at the top, with the first content below the sticky header, at phone widths too
  for (const width of [1100, 390, 320]) for (const hash of ["#results", "#method", "#play/offset/q4_K/64", "#play"]) {
    const c = await browser.newPage({ viewport: { width, height: 800 } });
    await c.goto(base + hash); await c.waitForSelector(hash === "#results" ? "#results-grid table" : hash === "#method" ? "#tab-method dl" : "#trace", { timeout: 60000 }); await c.waitForTimeout(200);
    const r = await c.evaluate(() => { const hd = document.querySelector("header").getBoundingClientRect().bottom, lede = document.querySelector(".panel:not(.hidden)").firstElementChild.getBoundingClientRect(); return { y: Math.round(scrollY), hd: Math.round(hd), top: Math.round(lede.top), bottom: Math.round(lede.bottom) }; });
    ok(r.y === 0 && r.top >= r.hd - 1, `cold ${hash} at ${width}px starts at the top, first paragraph below the header: ${JSON.stringify(r)}`);
    await c.close();
  }

  // narrow screens: no element sticks out of the viewport, and a table wider than the screen scrolls inside its own box, never the page
  for (const width of [390, 320]) {
    const m = await browser.newPage({ viewport: { width, height: 800 } });
    for (const tab of ["play", "results", "method"]) {
      await m.goto(base + "#" + tab); await m.waitForSelector("#tab-" + tab + ":not(.hidden)", { timeout: 60000 });
      if (tab === "results") await m.waitForSelector("#results-grid table", { timeout: 60000 });
      if (tab === "play") { await m.selectOption("#q-select", "q4_K"); await m.selectOption("#o-select", "64"); }
      const r = await m.evaluate((w) => {
        const out = [...document.querySelectorAll("body *")].filter((e) => !e.closest("pre, .table-scroll, svg") && e.getBoundingClientRect().width > 0 && e.getBoundingClientRect().right > w + 0.5).map((e) => e.tagName + "." + e.className + " " + Math.round(e.getBoundingClientRect().right));
        const tables = [...document.querySelectorAll("table")].filter((t) => t.offsetParent !== null && !t.closest(".table-scroll") && t.getBoundingClientRect().right > w + 0.5).length;
        return { out: out.slice(0, 3), tables, doc: document.documentElement.scrollWidth - document.documentElement.clientWidth };
      }, width);
      ok(r.out.length === 0 && r.doc <= 0 && r.tables === 0, `no overflow at ${width}px on #${tab}: ${JSON.stringify(r)}`);
    }
    await m.close();
  }
  await page.click('[data-tab="method"]');
  ok((await page.textContent("#tab-method")).includes("No model files, no network"), "method tab states there are no model files and no network");
  ok((await page.textContent("#tab-method")).includes("MIT, Copyright (c) 2023-2026 The ggml authors"), "method tab credits llama.cpp's licence");
} finally {
  await browser.close();
  server.close();
}
console.log(failed ? `browser: ${failed} FAILURES` : "browser: all flows pass");
process.exit(failed ? 1 : 0);
