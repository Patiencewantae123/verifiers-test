// Make the Chrome Web Store / Edge Add-ons images from the real extension:
//   store/screenshots/1-check.png, 2-results.png, 3-dark.png   (1280 x 800)
//   store/promo/small-tile.png (440 x 280) and marquee.png (1400 x 560)
//
//   node scripts/store-assets.mjs [--channel msedge|chrome|chromium]
//
// It loads the unpacked extension, runs the built-in example with the real model, captures the panel,
// and places each capture on a plain canvas with a short caption. Uses the e2e browser profile, so the
// model is downloaded only once.
import { mkdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { chromium } from "playwright-core";
import { ROOT } from "./build.mjs";

const args = process.argv.slice(2);
const channel = args.includes("--channel") ? args[args.indexOf("--channel") + 1] : "msedge";
const extension = join(ROOT, "extension");
const PANEL = { width: 400, height: 700 };

const context = await chromium.launchPersistentContext(join(ROOT, ".cache", "e2e-profile"), {
  channel: channel === "chromium" ? undefined : channel,
  headless: true,
  viewport: PANEL,
  deviceScaleFactor: 2,
  args: [`--disable-extensions-except=${extension}`, `--load-extension=${extension}`],
});

try {
  const worker = context.serviceWorkers()[0] ?? (await context.waitForEvent("serviceworker", { timeout: 20000 }));
  const page = await context.newPage();
  await page.goto(`chrome-extension://${new URL(worker.url()).host}/panel.html`);
  await page.getByRole("button", { name: "Try an example" }).click();
  const input = await page.screenshot();
  await page.getByRole("button", { name: "Check answer" }).click();
  await page.waitForFunction(() => /^Checked/.test(document.getElementById("status").textContent), null, { timeout: 15 * 60 * 1000 });
  await page.locator("#results li").nth(3).locator("summary").click(); // show one evidence passage
  await page.evaluate(() => window.scrollTo(0, document.getElementById("report").offsetTop - 12));
  const results = await page.screenshot();
  await page.emulateMedia({ colorScheme: "dark" });
  const dark = await page.screenshot();

  const icon = (await readFile(join(extension, "icons", "128.png"))).toString("base64");
  const png = (buffer) => `data:image/png;base64,${buffer.toString("base64")}`;
  const canvas = await context.newPage();
  const shot = async (file, size, html) => {
    await canvas.setViewportSize(size);
    await canvas.setContent(html, { waitUntil: "load" });
    await mkdir(join(ROOT, "store", file.split("/")[0]), { recursive: true });
    await canvas.screenshot({ path: join(ROOT, "store", file), scale: "css" });
    console.log(`store/${file}`);
  };
  const style = `<style>
    * { box-sizing: border-box; margin: 0; }
    body { font-family: "Segoe UI", system-ui, sans-serif; color: #1b1d26; overflow: hidden; }
    .wrap { display: flex; align-items: center; gap: 64px; height: 100vh; padding: 0 80px; background: #eef1fb; }
    .wrap.dark { background: #0f1117; color: #e7e8ee; }
    .text { flex: 1; } .brand { display: flex; align-items: center; gap: 12px; font-weight: 600; font-size: 22px; margin-bottom: 36px; }
    h1 { font-size: 44px; line-height: 1.12; letter-spacing: -.02em; margin-bottom: 20px; }
    p { font-size: 21px; line-height: 1.5; color: #4b4f60; max-width: 34ch; } .dark p { color: #a9adbd; }
    .panel { width: ${PANEL.width}px; height: ${PANEL.height}px; border-radius: 14px; overflow: hidden; flex: none;
      box-shadow: 0 18px 50px rgba(20, 30, 70, .22), 0 0 0 1px rgba(20, 30, 70, .10); }
    .panel img { display: block; width: 100%; }
  </style>`;
  const slide = (image, title, text, dark = false) => `${style}<div class="wrap${dark ? " dark" : ""}">
    <div class="text"><div class="brand"><img src="data:image/png;base64,${icon}" width="40" height="40" alt="">GroundCheck</div>
    <h1>${title}</h1><p>${text}</p></div><div class="panel"><img src="${png(image)}" alt=""></div></div>`;

  await shot("screenshots/1-check.png", { width: 1280, height: 800 }, slide(input,
    "Paste a source and the answer to check",
    "Or right-click any page: use the page or a selection as the source, and a selection as the answer."));
  await shot("screenshots/2-results.png", { width: 1280, height: 800 }, slide(results,
    "See which sentences the source does not support",
    "Each sentence is scored by a small language model and checked for numbers and names the source does not contain."));
  await shot("screenshots/3-dark.png", { width: 1280, height: 800 }, slide(dark,
    "Runs on your device",
    "No account and no server: your text never leaves the browser. The model is downloaded once and cached.", true));

  const tile = (width, height, big) => `${style}<div style="height:100vh;display:flex;align-items:center;gap:${big ? 40 : 18}px;
    padding:0 ${big ? 90 : 30}px;background:linear-gradient(135deg,#2348c9,#1a2f86);color:#fff">
    <div style="background:#fff;border-radius:24%;padding:${big ? 8 : 4}px;flex:none;box-shadow:0 8px 22px rgba(0,0,0,.25)">
    <img src="data:image/png;base64,${icon}" width="${big ? 150 : 76}" height="${big ? 150 : 76}" alt="" style="display:block"></div>
    <div><div style="font-size:${big ? 64 : 30}px;font-weight:700;letter-spacing:-.02em">GroundCheck</div>
    <div style="font-size:${big ? 30 : 15.5}px;line-height:1.35;margin-top:${big ? 12 : 6}px;opacity:.92;max-width:${big ? 22 : 15}em">
    Check AI answers against their sources, privately on your device.</div></div></div>`;
  await shot("promo/small-tile.png", { width: 440, height: 280 }, tile(440, 280, false));
  await shot("promo/marquee.png", { width: 1400, height: 560 }, tile(1400, 560, true));
} finally {
  await context.close();
}
