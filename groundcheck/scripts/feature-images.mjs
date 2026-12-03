// Draw the "how it works" images in a whiteboard style (dotted canvas, sticky notes, sections and
// connectors) around real captures of the extension:
//   store/functionality/1-how-it-works.png     the checking pipeline
//   store/functionality/2-ai-inside.png        the language model (natural language inference), with real outputs
//   store/functionality/3-right-click.png      sending text from a page
//   store/functionality/4-reading-results.png  what each part of a result means
//   store/functionality/5-privacy.png          what stays on the device
// All are 1280 x 800, the Chrome Web Store screenshot size.
//
//   node scripts/feature-images.mjs [--channel msedge|chrome|chromium]
import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { chromium } from "playwright-core";
import { VERDICT_LABELS, ruleHints, splitSentences, verdict } from "../extension/src/core.js";
import { EXAMPLE } from "../extension/src/example.js";
import { ROOT } from "./build.mjs";

const args = process.argv.slice(2);
const channel = args.includes("--channel") ? args[args.indexOf("--channel") + 1] : "msedge";
const extension = join(ROOT, "extension");
const OUT = join(ROOT, "store", "functionality");
const NOTICE = "Answer taken from the page. Press “Check answer”."; // as background.js writes it

const context = await chromium.launchPersistentContext(join(ROOT, ".cache", "e2e-profile"), {
  channel: channel === "chromium" ? undefined : channel,
  headless: true,
  viewport: { width: 400, height: 1700 },
  deviceScaleFactor: 2,
  args: [`--disable-extensions-except=${extension}`, `--load-extension=${extension}`],
});
const png = (buffer) => `data:image/png;base64,${buffer.toString("base64")}`;

async function main() {
try {
  // ------------------------------------------------------------ real captures of the side panel
  const worker = context.serviceWorkers()[0] ?? (await context.waitForEvent("serviceworker", { timeout: 20000 }));
  const panel = await context.newPage();
  await panel.goto(`chrome-extension://${new URL(worker.url()).host}/panel.html`);
  await worker.evaluate(([answer, text]) => chrome.storage.local.set({ source: "", answer, notice: { text, at: Date.now() } }),
    [EXAMPLE.answer, NOTICE]);
  await panel.locator("#notice").waitFor({ state: "visible" });
  const noticeShot = { image: png(await panel.screenshot({ clip: { x: 0, y: 0, width: 400, height: 560 } })), width: 400, height: 560 };

  await panel.getByRole("button", { name: "Try an example" }).click();
  await panel.getByRole("button", { name: "Check answer" }).click();
  await panel.waitForFunction(() => /^Checked/.test(document.getElementById("status").textContent), null, { timeout: 15 * 60 * 1000 });
  await panel.locator("#results li").nth(3).locator("summary").click();
  const reportTop = (await panel.locator("#report").boundingBox()).y - 12;
  const resultsShot = { image: png(await panel.screenshot({ clip: { x: 0, y: reportTop, width: 400, height: 700 } })), width: 400, height: 700 };

  const top = (await panel.locator(".threshold").boundingBox()).y - 12;
  const clip = { x: 0, y: top, width: 400, height: 1010 };
  const box = async (locator) => {
    const b = await locator.boundingBox();
    return { x: b.x - clip.x, y: b.y - clip.y, width: b.width, height: b.height };
  };
  const result = (i) => panel.locator("#results li").nth(i);
  const targets = {
    threshold: await box(panel.locator("#threshold")),
    summary: await box(panel.locator("#summary li").first()),
    chip: await box(result(2).locator(".chip")),
    meta: await box(result(2).locator(".meta")),
    evidence: await box(result(3).locator("summary")),
    copy: await box(panel.locator("#copy")),
  };
  const readShot = { image: png(await panel.screenshot({ clip })), width: clip.width, height: clip.height, targets };

  // ------------------------------------------------------------ real model outputs for the AI picture
  // Runs the same pinned model the extension uses, inside the extension page, on the example answer's
  // first sentence (true) and third sentence (planted wrong number), and keeps the tokens and the three class
  // probabilities. A paraphrase of the source's height sentence is scored too and only logged.
  const answer = splitSentences(EXAMPLE.answer).map((x) => x.text);
  const nli = await panel.evaluate(async ([premise, sentences]) => {
    const { AutoTokenizer, AutoModelForSequenceClassification, env } = await import("./lib/transformers.min.js");
    const { MODEL } = await import("./src/model.js");
    env.allowLocalModels = false;
    env.backends.onnx.wasm.wasmPaths = { wasm: new URL("./lib/ort-wasm-simd-threaded.asyncify.wasm", location.href).href };
    env.backends.onnx.wasm.numThreads = 1;
    const tokenizer = await AutoTokenizer.from_pretrained(MODEL.id, { revision: MODEL.revision });
    const model = await AutoModelForSequenceClassification.from_pretrained(MODEL.id,
      { revision: MODEL.revision, dtype: MODEL.dtype, device: "wasm" });
    const labels = model.config.id2label;
    const out = [];
    for (const sentence of sentences) {
      const inputs = tokenizer([premise], { text_pair: [sentence], padding: true, truncation: true });
      const { logits } = await model(inputs);
      const raw = Array.from(logits.data);
      const top = Math.max(...raw);
      const exps = raw.map((x) => Math.exp(x - top));
      const sum = exps.reduce((a, b) => a + b, 0);
      const probs = Object.fromEntries(exps.map((e, i) => [String(labels[i]).toLowerCase(), e / sum]));
      const ids = tokenizer.encode(sentence, { add_special_tokens: false });
      const tokens = typeof tokenizer.tokenize === "function" ? tokenizer.tokenize(sentence)
        : ids.map((id) => tokenizer.decode([id]));
      out.push({ sentence, probs, logits: raw, tokens, inputLength: inputs.input_ids.dims.at(-1) });
    }
    return out;
  }, [EXAMPLE.source, [answer[0], answer[2], "The tower is 330 metres tall."]]);
  console.log(JSON.stringify(nli.map((r) => ({ s: r.sentence, p: r.probs, tokens: r.tokens.length, len: r.inputLength }))));

  // ------------------------------------------------------------ the boards
  const board = await context.newPage();
  await board.setViewportSize({ width: 1280, height: 800 });
  await mkdir(OUT, { recursive: true });
  const draw = async (file, html) => {
    await board.setContent(`<!doctype html><html><head><meta charset="utf-8">${HEAD}</head><body>${html}${WIRES}</body></html>`,
      { waitUntil: "networkidle" });
    await board.evaluate(() => document.fonts.ready);
    await board.evaluate(() => window.drawWires());
    await board.screenshot({ path: join(OUT, file), scale: "css" });
    console.log(`store/functionality/${file}`);
  };

  await draw("1-how-it-works.png", howItWorks(resultsShot));
  await draw("2-ai-inside.png", aiInside(nli));
  await draw("3-right-click.png", rightClick(noticeShot));
  await draw("4-reading-results.png", readingResults(readShot));
  await draw("5-privacy.png", privacy());
} finally {
  await context.close();
}
}

// ---------------------------------------------------------------- shared look

function HEAD_() {
  return `<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap">
<style>
  * { box-sizing: border-box; }
  body { margin: 0; width: 1280px; height: 800px; overflow: hidden; position: relative; color: #1e1e1e;
    font-family: Inter, "Segoe UI", system-ui, sans-serif; background-color: #f5f5f2;
    background-image: radial-gradient(circle, #cfcfca 1.1px, transparent 1.4px); background-size: 24px 24px; }
  .title { position: absolute; left: 56px; top: 34px; }
  .title h1 { margin: 0; font-size: 34px; font-weight: 800; letter-spacing: -.02em; }
  .title p { margin: 6px 0 0; font-size: 17px; color: #57554f; }
  .section { position: absolute; border: 2px solid var(--c); border-radius: 18px; background: rgba(255,255,255,.72); }
  .section > .label { position: absolute; top: -15px; left: 18px; background: var(--c); color: #fff; font-weight: 700;
    font-size: 14px; padding: 5px 12px; border-radius: 8px; white-space: nowrap; }
  .sticky { position: absolute; padding: 14px 16px; font-size: 15px; line-height: 1.38; border-radius: 3px;
    box-shadow: 0 1px 2px rgba(0,0,0,.08), 0 8px 16px rgba(0,0,0,.10); }
  .sticky b { display: block; font-size: 17px; margin-bottom: 5px; letter-spacing: -.01em; }
  .yellow { background: #fff0a3; } .green { background: #c8f0cd; } .blue { background: #cfe5ff; }
  .pink { background: #ffd1e0; } .violet { background: #e3d6ff; } .orange { background: #ffdab3; }
  .shape { position: absolute; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center;
    padding: 10px 14px; background: #fff; border: 2px solid #1e1e1e; border-radius: 14px; font-weight: 700; font-size: 17px; }
  .shape small { display: block; margin-top: 4px; font-weight: 500; font-size: 13.5px; color: #57554f; line-height: 1.35; }
  .frame { position: absolute; }
  .frame > .name { font-size: 13px; font-weight: 600; color: #6c6a64; margin: 0 0 6px 2px; }
  .frame > img { display: block; border-radius: 10px; box-shadow: 0 0 0 1px rgba(0,0,0,.12), 0 12px 30px rgba(0,0,0,.14); }
  .pill { display: inline-block; font-size: 12px; font-weight: 800; letter-spacing: .05em; text-transform: uppercase; padding: 3px 9px; border-radius: 999px; }
  .p-bad { background: #fbe0dd; color: #a3231b; } .p-warn { background: #fdf0cf; color: #7a4f00; } .p-ok { background: #ddf2e5; color: #14653b; }
  svg.wires { position: absolute; left: 0; top: 0; width: 1280px; height: 800px; overflow: visible; pointer-events: none; }
  .wire-label { position: absolute; transform: translate(-50%, -50%); background: #fff; border: 1.5px solid #1e1e1e; border-radius: 8px;
    padding: 3px 9px; font-size: 13px; font-weight: 600; white-space: nowrap; }
  .wire-label.red { border-color: #d1453a; color: #a3231b; }
</style>`;
}
const HEAD = HEAD_();

// Connectors: each element with data-wire="fromId>toId|fromSide>toSide|label|style" is drawn as a curved arrow.
// A target can also be a point: "@x,y".
const WIRES = `<svg class="wires"><defs>
  <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="9" markerHeight="9" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="#1e1e1e"/></marker>
  <marker id="arrow-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="9" markerHeight="9" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="#d1453a"/></marker>
</defs></svg>
<script>
window.drawWires = () => {
  const svg = document.querySelector("svg.wires");
  const point = (ref, side) => {
    if (ref.startsWith("@")) { const [x, y] = ref.slice(1).split(",").map(Number); return { x, y, dx: 0, dy: 0 }; }
    const r = document.getElementById(ref).getBoundingClientRect();
    const sides = { left: [r.left, r.top + r.height / 2, -1, 0], right: [r.right, r.top + r.height / 2, 1, 0],
      top: [r.left + r.width / 2, r.top, 0, -1], bottom: [r.left + r.width / 2, r.bottom, 0, 1] };
    const [x, y, dx, dy] = sides[side];
    return { x, y, dx, dy };
  };
  for (const spec of window.WIRE_SPECS || []) {
    const [ends, sides, label = "", style = ""] = spec.split("|");
    const [a, b] = ends.split(">"); const [sa, sb] = sides.split(">");
    const p = point(a, sa), q = point(b, sb);
    const k = Math.max(36, Math.hypot(q.x - p.x, q.y - p.y) / 3);
    const qdx = q.dx || (p.x < q.x ? -1 : p.x > q.x ? 1 : 0) * 0, qdy = q.dy;
    const c1 = { x: p.x + p.dx * k, y: p.y + p.dy * k }, c2 = { x: q.x + (q.dx || 0) * k, y: q.y + (q.dy || 0) * k };
    const red = style.includes("red");
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", \`M\${p.x},\${p.y} C\${c1.x},\${c1.y} \${c2.x},\${c2.y} \${q.x},\${q.y}\`);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", red ? "#d1453a" : "#1e1e1e");
    path.setAttribute("stroke-width", "2.2");
    path.setAttribute("stroke-linecap", "round");
    if (style.includes("dashed")) path.setAttribute("stroke-dasharray", "7 6");
    if (!style.includes("noarrow")) path.setAttribute("marker-end", red ? "url(#arrow-red)" : "url(#arrow)");
    if (style.includes("both")) path.setAttribute("marker-start", "url(#arrow)");
    svg.appendChild(path);
    if (style.includes("dot")) {
      const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dot.setAttribute("cx", q.x); dot.setAttribute("cy", q.y); dot.setAttribute("r", "5");
      dot.setAttribute("fill", "#1e1e1e"); dot.setAttribute("stroke", "#fff"); dot.setAttribute("stroke-width", "2");
      svg.appendChild(dot);
    }
    if (label) {
      const mid = path.getPointAtLength(path.getTotalLength() / 2);
      const tag = document.createElement("div");
      tag.className = "wire-label" + (red ? " red" : "");
      tag.textContent = label;
      tag.style.left = mid.x + "px"; tag.style.top = mid.y + "px";
      document.body.appendChild(tag);
    }
  }
};
</script>`;

const wires = (specs) => `<script>window.WIRE_SPECS = ${JSON.stringify(specs)};</script>`;
const title = (h1, p) => `<div class="title"><h1>${h1}</h1><p>${p}</p></div>`;
const section = (label, color, x, y, w, h) =>
  `<div class="section" style="--c:${color};left:${x}px;top:${y}px;width:${w}px;height:${h}px"><span class="label">${label}</span></div>`;
const sticky = (id, color, x, y, w, h, head, body) =>
  `<div id="${id}" class="sticky ${color}" style="left:${x}px;top:${y}px;width:${w}px;height:${h}px"><b>${head}</b>${body}</div>`;
const shape = (id, x, y, w, h, head, body = "", extra = "") =>
  `<div id="${id}" class="shape" style="left:${x}px;top:${y}px;width:${w}px;height:${h}px;${extra}">${head}${body ? `<small>${body}</small>` : ""}</div>`;
const frame = (id, name, x, y, shot, width) =>
  `<div class="frame" style="left:${x}px;top:${y}px"><div class="name">${name}</div><img id="${id}" src="${shot.image}" width="${width}" height="${Math.round((width * shot.height) / shot.width)}" alt=""></div>`;

// ---------------------------------------------------------------- 1. how it works

function howItWorks(shot) {
  return title("How GroundCheck works", "Every sentence of the answer is checked against the source, on your device.")
    + section("1 · Your text", "#2f6fde", 56, 150, 262, 470)
    + sticky("source", "blue", 78, 182, 218, 170, "Source", "The passages or the web page the answer should be based on.")
    + sticky("answer", "yellow", 78, 420, 218, 170, "Answer", "The AI-generated text you want to check, sentence by sentence.")
    + section("2 · Checked on your device", "#7b4fd9", 366, 150, 516, 600)
    + sticky("split", "violet", 390, 182, 216, 140, "Split", "Answer → sentences.<br>Source → parts of up to 220 words.")
    + shape("model", 648, 182, 210, 140, "Language model", "Scores each sentence against each part. DeBERTa-v3 xsmall, in the browser.")
    + sticky("hints", "orange", 390, 372, 216, 140, "Rule hints", "Numbers and names the source never mentions.")
    + sticky("score", "green", 648, 372, 210, 140, "Unsupported score", "1 − the best entailment probability over all parts of the source.")
    + `<div id="verdict" class="shape" style="left:390px;top:556px;width:468px;height:170px;align-items:stretch;text-align:left;gap:9px;font-size:15px;font-weight:500">
        <div style="font-weight:800;font-size:17px">Verdict for each sentence</div>
        <div><span class="pill p-bad">Unsupported</span>&nbsp; score at or above the threshold (0.50)</div>
        <div><span class="pill p-warn">Check</span>&nbsp; a hint fired, or the score is close to the threshold</div>
        <div><span class="pill p-ok">Supported</span>&nbsp; everything else</div></div>`
    + frame("panel", "Side panel · result", 930, 118, shot, 300)
    + wires(["source>split|right>left", "answer>split|right>left", "split>model|right>left",
      "split>hints|bottom>top", "model>score|bottom>top", "hints>verdict|bottom>top", "score>verdict|bottom>top",
      "verdict>panel|right>left"]);
}

// ---------------------------------------------------------------- 2. the AI inside (natural language inference)

function aiInside(nli) {
  const [a, b] = nli; // answer sentences 1 and 3 of the built-in example
  const escape = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
  const percent = (p) => (p < 0.001 ? "<0.1%" : `${(100 * p).toFixed(1)}%`);
  const bars = (probs) => [["entailment", "#2f9a61"], ["neutral", "#9a9890"], ["contradiction", "#d1453a"]].map(([name, color]) => `
    <div style="display:grid;grid-template-columns:104px 1fr 58px;align-items:center;gap:8px;font-size:14px;font-weight:500">
      <span>${name}</span>
      <span style="height:14px;border-radius:7px;background:#ecebe6;overflow:hidden"><span style="display:block;height:100%;width:${(100 * probs[name]).toFixed(1)}%;background:${color}"></span></span>
      <span style="text-align:right;font-variant-numeric:tabular-nums;font-weight:700">${percent(probs[name])}</span></div>`).join("");
  const output = (id, x, y, r, tag) => {
    const score = 1 - r.probs.entailment;
    const v = verdict(score, ruleHints(r.sentence, EXAMPLE.source));
    const pill = { supported: "p-ok", uncertain: "p-warn", unsupported: "p-bad" }[v];
    return `<div id="${id}" class="shape" style="left:${x}px;top:${y}px;width:322px;height:256px;align-items:stretch;text-align:left;gap:9px;justify-content:flex-start">
      <div style="font-size:16px;font-weight:800">${tag} <span style="font-weight:500;color:#57554f">“${escape(r.sentence)}”</span></div>
      ${bars(r.probs)}
      <div style="font-size:14px;font-weight:500;margin-top:4px">Unsupported score = 1 − P(entailment) = <b>${score.toFixed(2)}</b></div>
      <div><span class="pill ${pill}">${VERDICT_LABELS[v]}</span></div></div>`;
  };
  const chips = b.tokens.map((t) => `<span style="font:600 13px Consolas,'Cascadia Mono',monospace;background:#f1edff;border:1px solid #cdbdfa;border-radius:6px;padding:2px 6px">${escape(t)}</span>`).join(" ");
  const mark = (text, color) => `<mark style="background:${color};border-radius:3px;padding:0 2px">${text}</mark>`;
  const source = escape(EXAMPLE.source).replace("on the Champ de Mars in Paris", mark("on the Champ de Mars in Paris", "#9be0ae"))
    .replace("330 metres", mark("330 metres", "#f6b3ae"));
  return title("The AI inside: natural language inference",
    "The model reads a part of the source and one sentence together, and judges whether the source entails the sentence.")
    + section("1 · Text pair", "#2f6fde", 56, 146, 340, 618)
    + `<div id="prem" class="sticky blue" style="left:76px;top:178px;width:300px;height:262px;font-size:12.6px;line-height:1.42">
        <b>Source part (premise)</b>${source}</div>`
    + sticky("hypA", "green", 76, 470, 300, 118, "Sentence A (hypothesis)", `“${escape(a.sentence)}” <br><i>matches the source</i>`)
    + sticky("hypB", "pink", 76, 618, 300, 118, "Sentence B (hypothesis)", `“${escape(b.sentence)}” <br><i>the source says 330, not 300</i>`)
    + section("2 · Language model", "#7b4fd9", 436, 146, 388, 618)
    + `<div id="tok" class="shape" style="left:460px;top:178px;width:340px;height:132px;gap:8px">Tokenizer
        <div style="display:flex;flex-wrap:wrap;gap:5px;justify-content:center">${chips}</div>
        <small>Sentence B as tokens from a 128,100-token vocabulary (▁ starts a word)</small></div>`
    + `<div id="fmt" class="shape" style="left:460px;top:336px;width:340px;height:84px;font:600 14px Consolas,'Cascadia Mono',monospace">
        [CLS] source part [SEP] sentence [SEP]<small style="font-family:Inter,'Segoe UI',sans-serif">read together: ${b.inputLength} tokens for this pair</small></div>`
    + shape("net", 460, 446, 340, 156, "DeBERTa-v3 xsmall transformer",
      "12 layers · 6 attention heads · 384 wide · 70 M parameters (48 M of them word embeddings).<br>Fine-tuned on SNLI and MultiNLI, about 940,000 labelled sentence pairs.")
    + shape("soft", 460, 628, 340, 110, "3 scores → softmax", "probabilities for entailment, neutral and contradiction, adding up to 100%")
    + section("3 · Real outputs (built-in example)", "#1f9d55", 860, 146, 364, 618)
    + output("outA", 882, 178, a, "A")
    + output("outB", 882, 478, b, "B")
    + wires(["prem>tok|right>left", "hypA>tok|right>left", "hypB>tok|right>left", "tok>fmt|bottom>top", "fmt>net|bottom>top",
      "net>soft|bottom>top", "soft>outA|right>left", "soft>outB|right>left"]);
}

// ---------------------------------------------------------------- 3. right-click

function rightClick(shot) {
  const answer = EXAMPLE.answer;
  const menu = (left, top, items, width) => `<div style="position:absolute;left:${left}px;top:${top}px;width:${width}px;background:#fff;
      border-radius:8px;padding:5px 0;box-shadow:0 0 0 1px rgba(0,0,0,.12),0 10px 26px rgba(0,0,0,.20);font:13.5px 'Segoe UI',system-ui,sans-serif">
      ${items.map((it) => it === "-" ? '<div style="height:1px;background:#e4e4e4;margin:5px 0"></div>'
        : `<div ${it.id ? `id="${it.id}"` : ""} style="display:flex;justify-content:space-between;padding:6px 14px;${it.on ? "background:#e8effd" : ""}">
           <span>${it.text}</span><span style="color:#777">${it.more ? "▸" : ""}</span></div>`).join("")}</div>`;
  return title("Use it while you browse", "Right-click on any page to send text to the side panel, which stays open next to it.")
    + `<div class="frame" style="left:56px;top:130px"><div class="name">Any web page</div>
       <div style="position:relative;width:640px;height:404px;background:#fff;border-radius:10px;box-shadow:0 0 0 1px rgba(0,0,0,.12),0 12px 30px rgba(0,0,0,.14);
         padding:26px 30px;font:15px/1.55 Georgia,'Times New Roman',serif;color:#222">
         <div style="font:600 13px Inter,'Segoe UI',sans-serif;color:#777;text-transform:uppercase;letter-spacing:.06em">Question</div>
         <div style="font:600 18px Inter,'Segoe UI',sans-serif;margin:4px 0 16px">How tall is the Eiffel Tower, and how long was it the tallest?</div>
         <div style="font:600 13px Inter,'Segoe UI',sans-serif;color:#777;text-transform:uppercase;letter-spacing:.06em">AI answer</div>
         <p style="margin:6px 0 0"><span style="background:#b9d6ff">${answer}</span></p>
       </div></div>`
    + menu(250, 360, [{ text: "Copy" }, { text: "Search the web for “The Eiffel Tower…”" }, "-",
      { text: "GroundCheck – check AI answers against sources", more: true, on: true }], 340)
    + menu(586, 446, [{ id: "item", text: "Check selection as the answer", on: true }, { text: "Add selection to the source" }], 250)
    + frame("panel", "Side panel", 940, 118, shot, 290)
    + sticky("s1", "yellow", 56, 600, 200, 150, "Check selection as the answer", "Puts the selected text in the Answer box.")
    + sticky("s2", "blue", 276, 600, 200, 150, "Add selection to the source", "Adds it to the Source box. Use it again to collect more passages.")
    + sticky("s3", "green", 496, 600, 200, 150, "Use this page as the source", "Right-click anywhere on a page: its visible text becomes the source.")
    + sticky("s4", "pink", 940, 560, 290, 104, "Then press Check answer", "The panel shows each sentence's verdict.")
    + wires(["item>@938,430|right>left"]);
}

// ---------------------------------------------------------------- 4. reading the results

function readingResults(shot) {
  const width = 330;
  const scale = width / shot.width;
  const left = 475;
  const top = 108 + 20; // frame name line
  const at = (b, fx = 0.5, fy = 0.5) => `@${Math.round(left + (b.x + b.width * fx) * scale)},${Math.round(top + (b.y + b.height * fy) * scale)}`;
  const t = shot.targets;
  return title("Reading the results", "What each part of a result tells you.")
    + `<div class="frame" style="left:${left}px;top:108px"><div class="name">Side panel</div>
       <img src="${shot.image}" width="${width}" height="${Math.round(shot.height * scale)}" alt=""
         style="display:block;border-radius:10px;box-shadow:0 0 0 1px rgba(0,0,0,.12),0 12px 30px rgba(0,0,0,.14)"></div>`
    + sticky("n1", "yellow", 56, 120, 330, 122, "Flag threshold", "Move it to flag more or fewer sentences. Results re-label at once, without running the model again.")
    + sticky("n2", "blue", 56, 300, 330, 104, "Summary", "How many sentences fall into each group.")
    + sticky("n3", "pink", 56, 462, 330, 122, "Verdict", "Supported, Check or Unsupported. Read the Unsupported ones first.")
    + sticky("n4", "violet", 892, 140, 332, 104, "Copy report", "Copies every result as plain text, for notes or a review.")
    + sticky("n5", "orange", 892, 302, 332, 140, "Score and hints", "0 means well supported, 1 means not supported. Hints name numbers or names the source never mentions.")
    + sticky("n6", "green", 892, 500, 332, 122, "Closest part of the source", "Open it to see the passage the model compared the sentence with.")
    + wires([`n1>${at(t.threshold, 0.08)}|right>left||dot`, `n2>${at(t.summary, 0.05)}|right>left||dot`,
      `n3>${at(t.chip, 0.05)}|right>left||dot`, `n4>${at(t.copy, 0.95)}|left>left||dot`,
      `n5>${at(t.meta, 0.97)}|left>left||dot`, `n6>${at(t.evidence, 0.62)}|left>left||dot`]);
}

// ---------------------------------------------------------------- 5. privacy

function privacy() {
  return title("Private by design", "Your text stays on your device. Only the model files are downloaded, once.")
    + section("Your browser · on your device", "#1f9d55", 56, 146, 830, 600)
    + shape("panel", 96, 200, 236, 118, "Side panel", "where you paste text and read results")
    + shape("worker", 500, 200, 236, 118, "Model worker", "scores sentences with WebAssembly, on the CPU")
    + shape("store", 96, 430, 236, 128, "Extension storage", "your source, answer and threshold, kept between uses")
    + shape("cache", 500, 430, 236, 128, "Model cache", "about 90 MB, kept by the browser after the first run", "border-radius:28px")
    + sticky("n1", "yellow", 96, 598, 236, 126, "No account", "No analytics, ads or tracking.")
    + sticky("n2", "pink", 500, 598, 236, 126, "You decide", "Clear removes your text. Uninstalling removes everything.")
    + shape("hub", 978, 420, 250, 136, "Hugging Face Hub", "model files at a pinned version")
    + shape("server", 978, 196, 250, 118, "Any other server", "developer, analytics, AI services", "border-style:dashed;color:#6c6a64")
    + `<div style="position:absolute;left:938px;top:218px;font:800 30px Inter,sans-serif;color:#d1453a">✕</div>`
    + wires(["panel>worker|right>left|sentences → scores|both", "worker>cache|bottom>top", "panel>store|bottom>top||both",
      "hub>cache|left>right|model files, once", "worker>server|right>left|your text: never sent|red dashed"]);
}

// Run after every helper above is defined.
await main();
