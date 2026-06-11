import { copyFile, mkdir, rm } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const source = join(root, "outputs", "token-tax.html");
const dist = join(root, "dist");

await rm(dist, { force: true, recursive: true });
await mkdir(dist, { recursive: true });
await copyFile(source, join(dist, "index.html"));
await copyFile(source, join(dist, "token-tax.html"));

console.log("Built dist/index.html and dist/token-tax.html");
