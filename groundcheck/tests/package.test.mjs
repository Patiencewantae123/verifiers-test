import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { test } from "node:test";
import { readZip, sha256, writeZip } from "../scripts/lib/archive.mjs";
import { ROOT, buildZip, checkExtension, extensionFiles } from "../scripts/build.mjs";

test("the extension passes every release check (run `npm run vendor` first)", async () => {
  assert.deepEqual(await checkExtension(), []);
});

test("ZIP files round-trip and are deterministic", () => {
  const entries = [
    { name: "b/data.bin", data: Buffer.from(Array.from({ length: 5000 }, (_, i) => i % 7)) },
    { name: "a.txt", data: Buffer.from("héllo wörld\n".repeat(50)) },
    { name: "empty.txt", data: Buffer.alloc(0) },
  ];
  const zip = writeZip(entries);
  assert.equal(sha256(zip), sha256(writeZip([...entries].reverse())));
  const back = readZip(zip);
  assert.deepEqual([...back.keys()], ["a.txt", "b/data.bin", "empty.txt"]);
  for (const { name, data } of entries) assert.ok(back.get(name).equals(data), name);
});

test("the upload ZIP holds exactly the extension files, with manifest.json at the top level", async () => {
  const files = readZip(await buildZip());
  assert.deepEqual([...files.keys()], await extensionFiles());
  assert.ok(files.has("manifest.json"));
  const manifest = await readFile(join(ROOT, "extension", "manifest.json"));
  assert.ok(files.get("manifest.json").equals(manifest));
});
