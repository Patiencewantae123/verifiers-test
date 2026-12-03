import {
  DEFAULT_THRESHOLD, VERDICT_LABELS, chunkEvidence, countWords, formatReport, ruleHints, splitSentences, tally, verdict,
} from "./src/core.js";
import { EXAMPLE } from "./src/example.js";
import { MODEL } from "./src/model.js";

const $ = (id) => document.getElementById(id);
const ui = {
  source: $("source"), answer: $("answer"), sourceCount: $("sourceCount"), answerCount: $("answerCount"),
  threshold: $("threshold"), thresholdValue: $("thresholdValue"), check: $("check"), stop: $("stop"),
  example: $("example"), clear: $("clear"), progress: $("progress"), progressBar: $("progressBar"),
  status: $("status"), notice: $("notice"), report: $("report"), summary: $("summary"), results: $("results"),
  copy: $("copy"),
};
const LONG_SOURCE_WORDS = 20000;
const SUMMARY_LABELS = { unsupported: "unsupported", uncertain: "to check", supported: "supported" };

let worker = null;
let pending = new Map();
let nextId = 0;
let running = false;
let last = null; // {results, chunks} of the last finished or stopped check

// ---------------------------------------------------------------- stored text and settings

// Text sent from the right-click menu while the panel is open (registered before the first read, so
// text stored while the panel is opening is not missed).
chrome.storage.onChanged.addListener((changes, area) => {
  if (area !== "local") return;
  for (const key of ["source", "answer"]) {
    if (changes[key] && changes[key].newValue !== ui[key].value) ui[key].value = changes[key].newValue ?? "";
  }
  if (changes.notice?.newValue) showNotice(changes.notice.newValue);
  updateCounts();
});

const stored = await chrome.storage.local.get(["source", "answer", "threshold", "notice"]);
ui.source.value = stored.source ?? "";
ui.answer.value = stored.answer ?? "";
ui.threshold.value = String(stored.threshold ?? DEFAULT_THRESHOLD);
showThreshold();
updateCounts();
if (stored.notice) showNotice(stored.notice);

for (const key of ["source", "answer"]) {
  ui[key].addEventListener("input", () => {
    updateCounts();
    chrome.storage.local.set({ [key]: ui[key].value });
  });
}

function showNotice(notice) {
  ui.notice.textContent = notice.text;
  ui.notice.hidden = false;
  chrome.storage.local.remove("notice");
}

function updateCounts() {
  const words = countWords(ui.source.value);
  const sentences = splitSentences(ui.answer.value).length;
  ui.sourceCount.textContent = `${words.toLocaleString()} word${words === 1 ? "" : "s"}`;
  ui.answerCount.textContent = `${sentences} sentence${sentences === 1 ? "" : "s"}`;
}

function threshold() {
  return Number(ui.threshold.value);
}

function showThreshold() {
  ui.thresholdValue.textContent = threshold().toFixed(2);
}

ui.threshold.addEventListener("input", () => {
  showThreshold();
  chrome.storage.local.set({ threshold: threshold() });
  if (last) render(last.results, last.chunks);
});

ui.example.addEventListener("click", () => {
  ui.source.value = EXAMPLE.source;
  ui.answer.value = EXAMPLE.answer;
  chrome.storage.local.set({ source: EXAMPLE.source, answer: EXAMPLE.answer });
  updateCounts();
  ui.check.focus();
});

ui.clear.addEventListener("click", () => {
  if (running) stop();
  ui.source.value = "";
  ui.answer.value = "";
  chrome.storage.local.set({ source: "", answer: "" });
  last = null;
  ui.report.hidden = true;
  ui.notice.hidden = true;
  setStatus("");
  updateCounts();
});

// ---------------------------------------------------------------- model worker

function startWorker() {
  worker = new Worker(new URL("./src/worker.js", import.meta.url), { type: "module" });
  const downloads = new Map();
  worker.addEventListener("message", ({ data }) => {
    if (data.type === "progress") {
      downloads.set(data.file, data);
      const loaded = [...downloads.values()].reduce((sum, d) => sum + d.loaded, 0);
      const total = [...downloads.values()].reduce((sum, d) => sum + d.total, 0);
      if (total > 1e6) {
        ui.progress.hidden = false;
        ui.progressBar.style.width = `${Math.min(100, (100 * loaded) / total).toFixed(1)}%`;
        setStatus(`Downloading the model (first run only): ${(loaded / 1e6).toFixed(0)} of ${(total / 1e6).toFixed(0)} MB…`);
      }
    } else if (data.type === "ready") {
      if (!ui.progress.hidden) setStatus("Model ready. Checking sentence 1…");
      ui.progress.hidden = true;
    } else if (data.type === "result" || data.type === "error") {
      const waiting = pending.get(data.id);
      pending.delete(data.id);
      if (!waiting) return;
      if (data.type === "result") waiting.resolve(data);
      else waiting.reject(new Error(data.message));
    }
  });
  worker.addEventListener("error", (event) => {
    for (const waiting of pending.values()) waiting.reject(new Error(event.message || "The model worker failed"));
    pending.clear();
  });
}

function scoreSentence(sentence, chunks) {
  if (!worker) startWorker();
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ type: "score", id, sentence, chunks });
  });
}

function stop() {
  worker?.terminate();
  worker = null;
  for (const waiting of pending.values()) waiting.reject(new DOMException("Stopped", "AbortError"));
  pending = new Map();
}

// ---------------------------------------------------------------- checking

ui.stop.addEventListener("click", stop);

ui.check.addEventListener("click", async () => {
  const source = ui.source.value.trim();
  const sentences = splitSentences(ui.answer.value).map((s) => s.text);
  if (!source || !sentences.length) {
    setStatus("Add a source and an answer first.");
    return;
  }
  const chunks = chunkEvidence(source);
  const results = [];
  last = { results, chunks };
  running = true;
  ui.check.disabled = true;
  ui.stop.hidden = false;
  ui.notice.hidden = true;
  ui.report.hidden = false;
  ui.results.replaceChildren();
  ui.summary.replaceChildren();
  ui.copy.disabled = true;
  const note = countWords(source) > LONG_SOURCE_WORDS ? " The source is long, so this may take several minutes." : "";
  try {
    for (let i = 0; i < sentences.length; i++) {
      setStatus(`${i === 0 ? "Loading the model and checking" : "Checking"} sentence ${i + 1} of ${sentences.length}…${note}`);
      const { score, bestChunk } = await scoreSentence(sentences[i], chunks);
      results.push({ sentence: sentences[i], score, bestChunk, hints: ruleHints(sentences[i], source) });
      render(results, chunks);
    }
    setStatus(`Checked ${sentences.length} sentence${sentences.length === 1 ? "" : "s"} against ${chunks.length} part${chunks.length === 1 ? "" : "s"} of the source.`);
  } catch (error) {
    if (error.name === "AbortError") {
      setStatus(results.length ? `Stopped after ${results.length} of ${sentences.length} sentences.` : "Stopped.");
    } else {
      console.error(error);
      setStatus(`Could not finish the check: ${error.message}. The first run needs an internet connection to download the model.`);
      stop();
    }
  } finally {
    running = false;
    ui.check.disabled = false;
    ui.stop.hidden = true;
    ui.progress.hidden = true;
    ui.copy.disabled = !results.length;
  }
});

function render(results, chunks) {
  const limit = threshold();
  for (const result of results) result.verdict = verdict(result.score, result.hints, limit);
  const counts = tally(results);
  ui.summary.replaceChildren(
    ...["unsupported", "uncertain", "supported"].map((kind) => {
      const li = document.createElement("li");
      li.className = kind;
      li.textContent = `${counts[kind]} ${SUMMARY_LABELS[kind]}`;
      return li;
    }),
  );
  ui.results.replaceChildren(...results.map((result) => item(result, chunks[result.bestChunk])));
}

function item(result, evidence) {
  const li = document.createElement("li");
  li.className = result.verdict;
  const chip = document.createElement("span");
  chip.className = "chip";
  chip.textContent = VERDICT_LABELS[result.verdict];
  const sentence = document.createElement("span");
  sentence.className = "sentence";
  sentence.textContent = result.sentence;
  const meta = document.createElement("div");
  meta.className = "meta";
  meta.textContent = [`unsupported score ${result.score.toFixed(2)}`, ...result.hints.map((h) => h.detail)].join(" · ");
  const details = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = "Closest part of the source";
  const text = document.createElement("p");
  text.textContent = evidence;
  details.append(summary, text);
  li.append(chip, sentence, meta, details);
  return li;
}

ui.copy.addEventListener("click", async () => {
  if (!last?.results.length) return;
  const report = formatReport(last.results, { threshold: threshold(), model: MODEL.label });
  try {
    await navigator.clipboard.writeText(report);
    setStatus("Report copied to the clipboard.");
  } catch {
    setStatus("Could not copy the report. Select the results and copy them instead.");
  }
});

function setStatus(text) {
  ui.status.textContent = text;
}
