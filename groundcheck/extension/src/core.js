// GroundCheck core: sentence splitting, evidence chunking, rule hints, verdicts and the text report.
// Pure functions without browser APIs, so they run unchanged in Node's test runner.

export const DEFAULT_THRESHOLD = 0.5;
/** Evidence chunks are at most this many words, so a chunk and a sentence fit the model's 512 tokens. */
export const CHUNK_WORDS = 220;

const ABBREVIATIONS = new Set([
  "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "fig", "figs",
  "no", "nos", "vol", "approx", "inc", "ltd", "co", "corp", "dept", "est", "u.s", "u.k", "jan", "feb",
  "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "p", "pp", "al", "cf",
]);
/** Abbreviations that often end a sentence too: they end one only when a capital letter follows. */
const CLOSING_ABBREVIATIONS = new Set(["a.m", "p.m", "etc", "inc", "ltd", "co", "corp"]);

/** Split text into sentences. Line breaks always end a sentence; abbreviations, single-letter
 *  initials and list markers ("2.") do not. Returns [{text, start, end}] with offsets into `text`. */
export function splitSentences(text) {
  const out = [];
  let offset = 0;
  for (const line of text.split(/\r?\n+/)) {
    const lineStart = text.indexOf(line, offset);
    offset = lineStart + line.length;
    let start = 0;
    const boundary = /[.!?]+["'”’)\]]*\s+/g;
    let match;
    while ((match = boundary.exec(line)) !== null) {
      const before = line.slice(start, match.index);
      const lastWord = (before.match(/([A-Za-z.]+)$/) || [""])[0].toLowerCase();
      const isInitial = /(^|\s)[A-Z]$/.test(before);
      const isListMarker = /^\s*\d+$/.test(before);
      const nextIsCapital = /^[A-Z"“'‘(]/.test(line.slice(boundary.lastIndex));
      if (CLOSING_ABBREVIATIONS.has(lastWord) ? !nextIsCapital : ABBREVIATIONS.has(lastWord) || isInitial || isListMarker) continue;
      pushSentence(out, line, start, boundary.lastIndex, lineStart);
      start = boundary.lastIndex;
    }
    pushSentence(out, line, start, line.length, lineStart);
  }
  return out;
}

function pushSentence(out, line, from, to, base) {
  const raw = line.slice(from, to);
  const trimmed = raw.trim().replace(/^(\d{1,2}[.)]|[-*•])\s+/, "");
  if (trimmed.length < 2) return;
  const lead = raw.indexOf(trimmed);
  out.push({ text: trimmed, start: base + from + lead, end: base + from + lead + trimmed.length });
}

export function countWords(text) {
  const words = text.trim().split(/\s+/);
  return words[0] === "" ? 0 : words.length;
}

/** Split evidence into chunks of at most `maxWords` words on sentence boundaries. A sentence longer
 *  than `maxWords` (for example page text without punctuation) is cut into word windows, so no part
 *  of the source is silently dropped by the model's input limit. */
export function chunkEvidence(evidence, maxWords = CHUNK_WORDS) {
  const pieces = [];
  for (const { text } of splitSentences(evidence)) {
    const words = text.split(/\s+/);
    for (let i = 0; i < words.length; i += maxWords) pieces.push(words.slice(i, i + maxWords));
  }
  const chunks = [];
  let current = [];
  for (const words of pieces) {
    if (current.length + words.length > maxWords && current.length) {
      chunks.push(current.join(" "));
      current = [];
    }
    current = current.concat(words);
  }
  if (current.length) chunks.push(current.join(" "));
  return chunks.length ? chunks : [evidence.trim()];
}

// ---------------------------------------------------------------- rule hints

const UNITS = {
  zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10,
  eleven: 11, twelve: 12, thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16, seventeen: 17,
  eighteen: 18, nineteen: 19,
};
const TENS = { twenty: 20, thirty: 30, forty: 40, fifty: 50, sixty: 60, seventy: 70, eighty: 80, ninety: 90 };
const SCALES = { hundred: 100, thousand: 1e3, million: 1e6, billion: 1e9, trillion: 1e12 };

/** Normalised quantities in a text: "1,280" -> "1280", "thirty-five" -> "35", "9 PM" -> "21:00",
 *  "35 million" -> "35" and "35000000". Single digits written as words ("one", "two") are too common in
 *  ordinary wording to be checked in an answer, so they count only with `smallWords` (used for the
 *  source, so that "2" in an answer matches "two" in the source) or before a scale ("two million"). */
export function quantities(text, { smallWords = false } = {}) {
  const found = new Set();
  const plain = text.replace(/(\d),(?=\d{3}\b)/g, "$1");
  for (const m of plain.matchAll(/\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)/gi)) {
    let hour = parseInt(m[1], 10) % 12;
    if (/p/i.test(m[3])) hour += 12;
    found.add(`${String(hour).padStart(2, "0")}:${m[2] || "00"}`);
  }
  let rest = plain.replace(/\b\d{1,2}(?::\d{2})?\s*(am|pm|a\.m\.|p\.m\.)/gi, " ");
  for (const m of rest.matchAll(/\b(\d{1,2}):(\d{2})\b/g)) found.add(`${m[1].padStart(2, "0")}:${m[2]}`);
  rest = rest.replace(/\b\d{1,2}:\d{2}\b/g, " ");
  for (const m of rest.matchAll(/\b(\d+(?:\.\d+)?)(?:\s+(hundred|thousand|million|billion|trillion)\b)?/gi)) {
    const value = parseFloat(m[1]);
    found.add(String(value));
    if (m[2]) found.add(String(value * SCALES[m[2].toLowerCase()]));
  }
  const words = plain.toLowerCase().match(/[a-z]+(?:-[a-z]+)?/g) || [];
  for (let i = 0; i < words.length; i++) {
    const [first, second] = words[i].split("-");
    const scale = words[i + 1] in SCALES ? SCALES[words[i + 1]] : null;
    let value = null;
    if (first in TENS) value = TENS[first] + (second in UNITS && UNITS[second] < 10 ? UNITS[second] : 0);
    else if (first in UNITS && (UNITS[first] >= 10 || smallWords || scale)) value = UNITS[first];
    if (value === null) continue;
    found.add(String(value));
    if (scale) found.add(String(value * scale));
  }
  return found;
}

const STOP_CAPS = new Set(["The", "A", "An", "It", "Its", "This", "That", "These", "Those", "In", "On", "At",
  "He", "She", "They", "We", "I", "But", "And", "Or", "However", "Yes", "No", "Dr", "Mr", "Mrs", "Ms", "Prof",
  "AM", "PM", "If", "When", "While", "After", "Before", "As", "For", "With", "By", "From", "To", "Of"]);

/** Capitalised names (several words allowed). A sentence-initial word counts only when it starts a
 *  name of several words. */
export function entities(sentence) {
  const out = [];
  const name = /\b([A-Z][\w'’-]*(?:\s+(?:of|de|van|von|the)?\s*[A-Z][\w'’-]*)*)/g;
  let match;
  while ((match = name.exec(sentence)) !== null) {
    const found = match[1].trim();
    const initial = match.index === 0 || /^[\s"'“‘(]*$/.test(sentence.slice(0, match.index));
    if (initial && !/\s/.test(found)) continue;
    if (STOP_CAPS.has(found)) continue;
    out.push(found);
  }
  return out;
}

const NAME_LINKS = new Set(["the", "of", "de", "van", "von"]);

/** A name is in the source when at least half of its words (possessive 's removed) occur there, so
 *  "Gustave Eiffel's" matches "Gustave Eiffel" but "Empire State Building" does not match a source
 *  that only mentions some other building. */
export function nameInSource(name, lowerEvidence) {
  const words = name.toLowerCase().split(/\s+/).map((w) => w.replace(/['’]s$/, "")).filter((w) => w.length > 1 && !NAME_LINKS.has(w));
  if (!words.length) return true;
  const found = words.filter((word) => new RegExp(`\\b${word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`).test(lowerEvidence));
  return found.length * 2 >= words.length;
}

/** Rule hints for one sentence: numbers (NUMERIC) and names (ENTITY) that do not occur in the source. */
export function ruleHints(sentence, evidence) {
  const hints = [];
  const known = quantities(evidence, { smallWords: true });
  const missing = [...quantities(sentence)].filter((q) => !known.has(q));
  if (missing.length) hints.push({ type: "NUMERIC", detail: `number not in source: ${missing.join(", ")}` });
  const lower = evidence.toLowerCase();
  const unknown = entities(sentence).filter((found) => !nameInSource(found, lower));
  if (unknown.length) hints.push({ type: "ENTITY", detail: `name not in source: ${unknown.join(", ")}` });
  return hints;
}

/** unsupported: the model score reaches the threshold; uncertain ("check"): a rule hint fired or the
 *  score is within 30% of the threshold; supported: otherwise. */
export function verdict(unsupportedScore, hints, threshold = DEFAULT_THRESHOLD) {
  if (unsupportedScore >= threshold) return "unsupported";
  if (hints.length || unsupportedScore >= threshold * 0.7) return "uncertain";
  return "supported";
}

export const VERDICT_LABELS = { supported: "Supported", uncertain: "Check", unsupported: "Unsupported" };

export function tally(results) {
  const counts = { supported: 0, uncertain: 0, unsupported: 0 };
  for (const result of results) counts[result.verdict]++;
  return counts;
}

/** Plain-text report of a finished check, for the clipboard. */
export function formatReport(results, { threshold, model }) {
  const counts = tally(results);
  const lines = [
    `GroundCheck report (${model}, flag threshold ${threshold.toFixed(2)})`,
    `${counts.unsupported} unsupported, ${counts.uncertain} to check, ${counts.supported} supported`,
    "",
  ];
  results.forEach((result, i) => {
    lines.push(`${i + 1}. [${VERDICT_LABELS[result.verdict].toUpperCase()}] ${result.sentence}`);
    const notes = [`unsupported score ${result.score.toFixed(2)}`, ...result.hints.map((h) => h.detail)];
    lines.push(`   ${notes.join("; ")}`);
  });
  lines.push("", "Flags are prompts to check, not proof of error.");
  return lines.join("\n");
}
