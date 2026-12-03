// Check the extension and package it for the Chrome Web Store / Edge Add-ons.
//
//   npm run check    run the checks only
//   npm run build    run the checks, then write release/groundcheck-<version>.zip
//
// The ZIP is deterministic (sorted entries, fixed timestamps): the same source gives the same bytes.
import { existsSync } from "node:fs";
import { mkdir, readdir, readFile, writeFile } from "node:fs/promises";
import { dirname, join, relative, sep } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { sha256, writeZip } from "./lib/archive.mjs";

export const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const EXTENSION = join(ROOT, "extension");

/** The permissions explained in store/listing.md. A new permission must be justified there first. */
export const DOCUMENTED_PERMISSIONS = ["activeTab", "contextMenus", "scripting", "sidePanel", "storage"];
const LIMITS = { name: 75, short_name: 12, description: 132 };

export async function extensionFiles(dir = EXTENSION) {
  const out = [];
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    if (entry.name.startsWith(".") || entry.name === "Thumbs.db") continue;
    const path = join(dir, entry.name);
    if (entry.isDirectory()) out.push(...(await extensionFiles(path)));
    else out.push(relative(EXTENSION, path).split(sep).join("/"));
  }
  return out.sort();
}

function pngSize(buffer) {
  if (buffer.toString("ascii", 1, 4) !== "PNG") return null;
  return [buffer.readUInt32BE(16), buffer.readUInt32BE(20)];
}

/** Every problem that would make the package fail review or behave differently from the source. */
export async function checkExtension() {
  const problems = [];
  const manifest = JSON.parse(await readFile(join(EXTENSION, "manifest.json"), "utf8"));
  const pkg = JSON.parse(await readFile(join(ROOT, "package.json"), "utf8"));
  const files = await extensionFiles();
  const has = (path) => files.includes(path);

  if (manifest.manifest_version !== 3) problems.push("manifest_version must be 3");
  if (manifest.version !== pkg.version) problems.push(`manifest version ${manifest.version} differs from package.json ${pkg.version}`);
  if (!/^\d+(\.\d+){0,3}$/.test(manifest.version)) problems.push(`version "${manifest.version}" is not 1-4 dot-separated integers`);
  for (const [field, limit] of Object.entries(LIMITS)) {
    if ((manifest[field] ?? "").length > limit) problems.push(`${field} is ${manifest[field].length} characters (limit ${limit})`);
  }
  const permissions = [...(manifest.permissions ?? [])].sort();
  if (JSON.stringify(permissions) !== JSON.stringify(DOCUMENTED_PERMISSIONS)) {
    problems.push(`permissions ${permissions.join(", ")} differ from the documented ${DOCUMENTED_PERMISSIONS.join(", ")}`);
  }
  if (manifest.host_permissions?.length) problems.push("host_permissions are not documented in store/listing.md");
  const csp = manifest.content_security_policy?.extension_pages ?? "";
  if (/https?:|\*|'unsafe-eval'|'unsafe-inline'/.test(csp)) problems.push(`extension_pages CSP allows remote or eval code: ${csp}`);

  const referenced = [manifest.side_panel?.default_path, manifest.background?.service_worker,
    ...Object.values(manifest.icons ?? {}), ...Object.values(manifest.action?.default_icon ?? {})].filter(Boolean);
  for (const path of referenced) if (!has(path)) problems.push(`manifest refers to missing file ${path}`);
  for (const [size, path] of Object.entries(manifest.icons ?? {})) {
    if (!has(path)) continue;
    const dims = pngSize(await readFile(join(EXTENSION, path)));
    if (!dims || dims[0] !== Number(size) || dims[1] !== Number(size)) problems.push(`${path} is not a ${size}x${size} PNG`);
  }

  for (const path of files.filter((f) => /\.(html|js|mjs|css)$/.test(f) && !f.startsWith("lib/"))) {
    const text = await readFile(join(EXTENSION, path), "utf8");
    if (/<script[^>]+src=["']https?:/i.test(text)) problems.push(`${path} loads a remote script`);
    if (/\bimport\s*(?:[^"'()]*from\s*)?["']https?:/.test(text) || /importScripts\(\s*["']https?:/.test(text)) {
      problems.push(`${path} imports remote code`);
    }
    if (/\beval\(|new Function\(/.test(text)) problems.push(`${path} uses eval or new Function`);
    if (/\.innerHTML\s*=(?!\s*["'`]\s*["'`])/.test(text)) problems.push(`${path} assigns innerHTML (use textContent)`);
  }

  const lock = JSON.parse(await readFile(join(ROOT, "vendor.lock.json"), "utf8"));
  for (const pkgEntry of lock.packages) {
    for (const target of Object.values(pkgEntry.files)) {
      if (!has(target.to)) {
        problems.push(`${target.to} is missing: run "npm run vendor"`);
      } else if (sha256(await readFile(join(EXTENSION, target.to))) !== target.sha256) {
        problems.push(`${target.to} differs from vendor.lock.json: run "npm run vendor"`);
      }
    }
  }
  const vendored = new Set(lock.packages.flatMap((p) => Object.values(p.files).map((f) => f.to)));
  for (const path of files.filter((f) => f.startsWith("lib/"))) {
    if (!vendored.has(path)) problems.push(`${path} is in lib/ but not in vendor.lock.json`);
  }
  if (!has("THIRD_PARTY_NOTICES.txt")) problems.push("THIRD_PARTY_NOTICES.txt is missing");
  return problems;
}

export async function buildZip() {
  const files = await extensionFiles();
  const entries = await Promise.all(files.map(async (name) => ({ name, data: await readFile(join(EXTENSION, name)) })));
  return writeZip(entries);
}

async function main() {
  const problems = await checkExtension();
  if (problems.length) {
    console.error(`${problems.length} problem(s):\n- ${problems.join("\n- ")}`);
    process.exit(1);
  }
  const { version } = JSON.parse(await readFile(join(EXTENSION, "manifest.json"), "utf8"));
  console.log(`Checks passed for GroundCheck ${version} (${(await extensionFiles()).length} files).`);
  if (process.argv.includes("--check")) return;
  const zip = await buildZip();
  const out = join(ROOT, "release", `groundcheck-${version}.zip`);
  await mkdir(dirname(out), { recursive: true });
  await writeFile(out, zip);
  await writeFile(`${out}.sha256`, `${sha256(zip)}  groundcheck-${version}.zip\n`);
  console.log(`Wrote ${relative(ROOT, out)} (${(zip.length / 1e6).toFixed(1)} MB, sha256 ${sha256(zip)})`);
}

if (import.meta.url === pathToFileURL(process.argv[1]).href && existsSync(EXTENSION)) await main();
