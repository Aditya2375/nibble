// static integrity: the site references exactly what ships, and no private paths or secrets leak into docs/.
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";

let failed = 0;
function ok(cond, name) { if (!cond) { failed++; console.error("FAIL " + name); } }
const root = new URL("..", import.meta.url).pathname;
const html = readFileSync(join(root, "docs/index.html"), "utf8");
const refs = [...html.matchAll(/(?:src|href)="([^"#]+)"/g)].map((m) => m[1]).filter((u) => !u.startsWith("http") && !u.startsWith("mailto"));
for (const r of refs) { try { statSync(join(root, "docs", r)); } catch { ok(false, `missing asset referenced by index.html: ${r}`); } }
ok(refs.includes("app.js") && refs.includes("style.css") && refs.includes("icon.svg"), "core assets referenced");
ok(html.includes('type="module" src="app.js"'), "app.js loaded as a module");
const app = readFileSync(join(root, "docs/app.js"), "utf8");
for (const m of "./eval.js".split(" ")) ok(app.includes(`from "${m}"`), `app.js imports ${m}`);
for (const f of readdirSync(join(root, "docs"))) {
  const body = readFileSync(join(root, "docs", f), "utf8");
  ok(!/(\/home\/|\/tmp\/|users\.noreply|BEGIN [A-Z ]*PRIVATE KEY)/i.test(body), `no private paths or secrets in docs/${f}`);
}
console.log(failed ? `web: ${failed} FAILURES` : "web: static integrity holds");
process.exit(failed ? 1 : 0);
