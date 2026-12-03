// End-to-end smoke test: load the unpacked extension into a real Chromium browser, open the side panel
// page, run the built-in example with the real model, and check the verdicts.
//
//   npm run test:e2e                       Microsoft Edge (default)
//   npm run test:e2e -- --channel chrome   Google Chrome, or "chromium" for Playwright's own build
//   npm run test:e2e -- --headed           show the browser window
//   npm run test:e2e -- --shots store/raw  also save screenshots of the panel (light and dark)
//   npm run test:e2e -- --extension DIR    test another folder, such as an unzipped release ZIP
//
// The browser profile is kept in .cache/e2e-profile, so the model is downloaded only on the first run.
import { mkdir } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const args = process.argv.slice(2);
const option = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const channel = option("--channel", "msedge");
const shots = option("--shots", null);
const extension = resolve(option("--extension", join(root, "extension"))); // or an unzipped release

const context = await chromium.launchPersistentContext(join(root, ".cache", "e2e-profile"), {
  channel: channel === "chromium" ? undefined : channel,
  headless: !args.includes("--headed"),
  viewport: { width: 420, height: 900 },
  args: [`--disable-extensions-except=${extension}`, `--load-extension=${extension}`],
});
let failed = false;
const check = (ok, what) => {
  console.log(`${ok ? "ok  " : "FAIL"} ${what}`);
  if (!ok) failed = true;
};

try {
  const worker = context.serviceWorkers()[0] ?? (await context.waitForEvent("serviceworker", { timeout: 20000 }));
  const id = new URL(worker.url()).host;
  check(Boolean(id), `extension loaded (id ${id})`);

  const page = await context.newPage();
  const problems = [];
  page.on("console", (message) => message.type() === "error" && problems.push(message.text()));
  page.on("pageerror", (error) => problems.push(error.message));
  await page.goto(`chrome-extension://${id}/panel.html`);

  const behavior = await worker.evaluate(() => chrome.sidePanel.getPanelBehavior());
  check(behavior.openPanelOnActionClick === true, "the toolbar button opens the side panel");
  // What the right-click menu does after a click: store the text and a notice for the open panel.
  await worker.evaluate(() => chrome.storage.local.set({
    answer: "A sentence selected on a page.", notice: { text: "Answer taken from the page.", at: Date.now() },
  }));
  await page.waitForFunction(() => document.getElementById("answer").value === "A sentence selected on a page.",
    null, { timeout: 5000 });
  check(await page.locator("#notice").isVisible(), "text sent from the right-click menu appears in the open panel");

  await page.getByRole("button", { name: "Try an example" }).click();
  check((await page.locator("#answerCount").textContent()) === "5 sentences", "example fills 5 answer sentences");

  const started = Date.now();
  await page.getByRole("button", { name: "Check answer" }).click();
  await page.waitForFunction(() => /^Checked|^Could not|^Stopped/.test(document.getElementById("status").textContent),
    null, { timeout: 15 * 60 * 1000 });
  const status = await page.locator("#status").textContent();
  check(status.startsWith("Checked 5 sentences"), `check finished: "${status}" (${((Date.now() - started) / 1000).toFixed(0)} s)`);

  const rows = await page.locator("#results li").evaluateAll((items) =>
    items.map((li) => ({ verdict: li.className, text: li.querySelector(".sentence").textContent, meta: li.querySelector(".meta").textContent })));
  for (const row of rows) console.log(`     ${row.verdict.padEnd(11)} ${row.meta.padEnd(60)} ${row.text}`);
  check(rows.length === 5, "5 results shown");
  check(rows[0]?.verdict === "supported" && rows[1]?.verdict === "supported", "the two correct sentences are supported");
  check(rows.slice(2).every((row) => row.verdict !== "supported"), "the three planted errors are all flagged");
  check(/number not in source: 300/.test(rows[2]?.meta ?? ""), "the wrong height gets a number hint");

  // Moving the threshold re-labels the results without re-running the model.
  await page.locator("#threshold").fill("0.9");
  const relabelled = await page.locator("#results li").evaluateAll((items) => items.map((li) => li.className));
  check(relabelled.length === 5, "threshold change keeps the results");

  if (shots) {
    await mkdir(join(root, shots), { recursive: true });
    await page.locator("#threshold").fill("0.5");
    for (const scheme of ["light", "dark"]) {
      await page.emulateMedia({ colorScheme: scheme });
      await page.screenshot({ path: join(root, shots, `panel-${scheme}.png`), fullPage: true });
    }
    await page.emulateMedia({ colorScheme: "light" });
    console.log(`     screenshots saved in ${shots}`);
  }
  check(problems.length === 0, `no console errors${problems.length ? `: ${problems.join(" | ")}` : ""}`);
} catch (error) {
  check(false, error.message);
} finally {
  await context.close();
}
process.exit(failed ? 1 : 0);
