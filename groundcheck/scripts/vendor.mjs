// Download the pinned third-party browser files listed in vendor.lock.json into extension/lib/.
//
//   npm run vendor            download (or reuse .cache/), verify, extract
//   npm run vendor -- --record  also write each extracted file's SHA-256 into vendor.lock.json
//
// Each tarball must match its npm integrity hash, and each extracted file must match the SHA-256
// recorded in the lock file, so a build always contains exactly the reviewed bytes.
import { existsSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { integrity, readTgz, sha256 } from "./lib/archive.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const lockPath = join(root, "vendor.lock.json");
const record = process.argv.includes("--record");
const lock = JSON.parse(await readFile(lockPath, "utf8"));
const cache = join(root, ".cache");
await mkdir(cache, { recursive: true });

for (const pkg of lock.packages) {
  const cached = join(cache, pkg.tarball.split("/").pop());
  let tarball;
  if (existsSync(cached)) {
    tarball = await readFile(cached);
  } else {
    process.stdout.write(`Downloading ${pkg.name}@${pkg.version}… `);
    const response = await fetch(pkg.tarball);
    if (!response.ok) throw new Error(`${pkg.tarball}: HTTP ${response.status}`);
    tarball = Buffer.from(await response.arrayBuffer());
    console.log(`${(tarball.length / 1e6).toFixed(1)} MB`);
  }
  if (integrity(tarball) !== pkg.integrity) {
    throw new Error(`${pkg.name}@${pkg.version}: integrity mismatch; the download is not the pinned package`);
  }
  await writeFile(cached, tarball);
  const files = readTgz(tarball);
  for (const [from, target] of Object.entries(pkg.files)) {
    const data = files.get(from);
    if (!data) throw new Error(`${pkg.name}@${pkg.version}: ${from} is not in the package`);
    const hash = sha256(data);
    if (record) {
      target.sha256 = hash;
    } else if (target.sha256 && target.sha256 !== hash) {
      throw new Error(`${from}: SHA-256 ${hash} differs from the lock file`);
    }
    const out = join(root, "extension", target.to);
    await mkdir(dirname(out), { recursive: true });
    await writeFile(out, data);
    console.log(`  ${target.to}  ${(data.length / 1e6).toFixed(2)} MB  sha256 ${hash.slice(0, 16)}…`);
  }
}
if (record) {
  await writeFile(lockPath, `${JSON.stringify(lock, null, 2)}\n`);
  console.log("Recorded file hashes in vendor.lock.json");
}
