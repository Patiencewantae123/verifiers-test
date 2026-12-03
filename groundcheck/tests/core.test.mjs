import assert from "node:assert/strict";
import { describe, test } from "node:test";
import {
  chunkEvidence, countWords, entities, formatReport, nameInSource, quantities, ruleHints, splitSentences, tally, verdict,
} from "../extension/src/core.js";
import { EXAMPLE } from "../extension/src/example.js";

const texts = (text) => splitSentences(text).map((s) => s.text);

describe("splitSentences", () => {
  test("splits on sentence ends and line breaks", () => {
    assert.deepEqual(texts("One fact here. Another one!\nA third line"), ["One fact here.", "Another one!", "A third line"]);
  });
  test("keeps abbreviations, initials and decimals inside a sentence", () => {
    assert.deepEqual(texts("Dr. Smith met J. K. Rowling, e.g. at 3.5 p.m. on Monday. Then he left."),
      ["Dr. Smith met J. K. Rowling, e.g. at 3.5 p.m. on Monday.", "Then he left."]);
  });
  test("ends a sentence at p.m. or etc. only when a capital letter follows", () => {
    assert.deepEqual(texts("The shop closes at 9 p.m. It opens at 8 a.m. on weekdays."),
      ["The shop closes at 9 p.m.", "It opens at 8 a.m. on weekdays."]);
  });
  test("splits a sentence that ends with a number before one that starts with a number", () => {
    assert.deepEqual(texts("It opened in 1937. 2,180 people came."), ["It opened in 1937.", "2,180 people came."]);
  });
  test("drops list markers and keeps offsets into the original text", () => {
    const text = "Intro.\n2. Second item here.\n- Bullet point";
    const parts = splitSentences(text);
    assert.deepEqual(parts.map((s) => s.text), ["Intro.", "Second item here.", "Bullet point"]);
    for (const part of parts) assert.equal(text.slice(part.start, part.end), part.text);
  });
  test("handles Windows line endings and empty input", () => {
    assert.deepEqual(texts("A first line.\r\nA second line."), ["A first line.", "A second line."]);
    assert.deepEqual(texts("   "), []);
  });
});

describe("chunkEvidence", () => {
  test("groups sentences up to the word limit", () => {
    const chunks = chunkEvidence("One two three. Four five six. Seven eight nine.", 6);
    assert.deepEqual(chunks, ["One two three. Four five six.", "Seven eight nine."]);
  });
  test("cuts a very long unpunctuated text into windows instead of dropping it", () => {
    const words = Array.from({ length: 500 }, (_, i) => `w${i}`).join(" ");
    const chunks = chunkEvidence(words, 220);
    assert.deepEqual(chunks.map(countWords), [220, 220, 60]);
    assert.equal(chunks.join(" "), words);
  });
  test("every chunk of the example fits the model input", () => {
    for (const chunk of chunkEvidence(EXAMPLE.source)) assert.ok(countWords(chunk) <= 220);
  });
});

describe("quantities", () => {
  test("normalises digits, thousands separators, times and number words", () => {
    const found = quantities("At 9 PM, 1,280 people paid $35 million; thirty-five came at 21:30.");
    for (const value of ["21:00", "1280", "35", "35000000", "21:30"]) assert.ok(found.has(value), value);
  });
  test("reads compound number words with a scale", () => {
    const found = quantities("It cost thirty-five million dollars and two million more.");
    for (const value of ["35", "35000000", "2", "2000000"]) assert.ok(found.has(value), value);
  });
  test("ignores small number words in answers but not in sources", () => {
    assert.ok(!quantities("one of the reasons").has("1"));
    assert.ok(quantities("one of the reasons", { smallWords: true }).has("1"));
  });
});

describe("rule hints", () => {
  test("finds names, skipping a single sentence-initial word", () => {
    assert.deepEqual(entities("The Golden Gate Bridge was built by Joseph Strauss in California."),
      ["The Golden Gate Bridge", "Joseph Strauss", "California"]);
    assert.deepEqual(entities("Paris is large."), []);
  });
  test("matches names by most of their words", () => {
    const source = "gustave eiffel's company built it. the chrysler building came later.";
    assert.ok(nameInSource("Gustave Eiffel's", source));
    assert.ok(!nameInSource("Empire State Building", source));
  });
  test("flags numbers and names missing from the source", () => {
    const source = "The bridge opened in May 1937. Its main span is 1,280 m long. Joseph Strauss was chief engineer.";
    assert.deepEqual(ruleHints("Its main span is 2,180 m long.", source).map((h) => h.type), ["NUMERIC"]);
    assert.deepEqual(ruleHints("It was designed by Charles Ellis.", source).map((h) => h.type), ["ENTITY"]);
    assert.deepEqual(ruleHints("Joseph Strauss led the work from 1937.", source), []);
    assert.deepEqual(ruleHints("Two engineers were involved.", "There were 2 engineers."), []);
  });
  test("flags the planted errors of the built-in example", () => {
    const flagged = splitSentences(EXAMPLE.answer).map((s) => ruleHints(s.text, EXAMPLE.source).length > 0);
    assert.deepEqual(flagged, [false, false, true, true, false]);
  });
});

describe("verdict and report", () => {
  test("applies the threshold and the near-threshold band", () => {
    assert.equal(verdict(0.9, []), "unsupported");
    assert.equal(verdict(0.5, []), "unsupported");
    assert.equal(verdict(0.4, []), "uncertain");
    assert.equal(verdict(0.1, [{ type: "NUMERIC" }]), "uncertain");
    assert.equal(verdict(0.1, []), "supported");
    assert.equal(verdict(0.6, [], 0.8), "uncertain");
  });
  test("counts verdicts and writes a plain-text report", () => {
    const results = [
      { sentence: "A.", score: 0.02, hints: [], verdict: "supported" },
      { sentence: "B 300.", score: 0.97, hints: [{ type: "NUMERIC", detail: "number not in source: 300" }], verdict: "unsupported" },
    ];
    assert.deepEqual(tally(results), { supported: 1, uncertain: 0, unsupported: 1 });
    const report = formatReport(results, { threshold: 0.5, model: "test model" });
    assert.match(report, /test model, flag threshold 0\.50/);
    assert.match(report, /1 unsupported, 0 to check, 1 supported/);
    assert.match(report, /2\. \[UNSUPPORTED\] B 300\.\n {3}unsupported score 0\.97; number not in source: 300/);
  });
});
