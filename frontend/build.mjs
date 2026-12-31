// Build `editor.js` and `editor.css` into the Python package. Users of yamelias never need Node.

import { createHash } from "node:crypto";
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

import * as esbuild from "esbuild";

const here = dirname(fileURLToPath(import.meta.url));
const out = resolve(here, "../src/yamelias/cli/web_assets");

/** Identify the sources, so that a test without Node can tell when somebody forgot to build. */
function sourceHash() {
  const files = ["build.mjs", "package-lock.json", "package.json", ...readdirSync(join(here, "src")).map((name) => `src/${name}`)].sort();
  const hash = createHash("sha256");
  for (const name of files) hash.update(`${name}\n${readFileSync(join(here, name), "utf8").replaceAll("\r\n", "\n")}\n`);
  return hash.digest("hex");
}

/** Return the license of every package in the bundle: they must travel with it. */
function licenses(inputs) {
  const names = new Set();
  for (const input of inputs) {
    const parts = relative(here, resolve(here, input)).split(sep);
    const at = parts.lastIndexOf("node_modules");
    if (at >= 0) names.add(parts.slice(at + 1, at + (parts[at + 1].startsWith("@") ? 3 : 2)).join("/"));
  }
  return [...names].sort().map((name) => {
    const folder = join(here, "node_modules", name);
    const { version, license, repository } = JSON.parse(readFileSync(join(folder, "package.json"), "utf8"));
    const file = readdirSync(folder).find((item) => /^licen[sc]e/i.test(item));
    if (!file && !license) throw new Error(`${name} does not say its license.`);
    const text = file ? readFileSync(join(folder, file), "utf8").trim() : `License: ${license}. Source: ${repository?.url ?? repository}`;
    return `${name} ${version}\n\n${text}`;
  }).join("\n\n----\n\n");
}

const finish = {
  name: "finish",
  setup(build) {
    build.onEnd((result) => {
      if (result.errors.length) return;
      const stamp = `/* Built from frontend/ (see README.md). Do not edit. Source: ${sourceHash()} */\n`;
      for (const { path, text } of result.outputFiles) {
        const { inputs } = result.metafile.outputs[relative(here, path).replaceAll(sep, "/")];
        const terms = licenses(Object.keys(inputs)).replaceAll("*/", "* /").replace(/\r\n/g, "\n").replace(/[ \t]+$/gm, "");
        const content = `${stamp}${text.trimEnd()}\n/*\nLicenses of the packages in this file:\n\n${terms}\n*/\n`;
        writeFileSync(path, content);
        console.log(`${relative(resolve(here, ".."), path)}  ${(content.length / 1024).toFixed(0)} kB`);
      }
    });
  },
};

const options = {
  absWorkingDir: here,
  entryPoints: { editor: "src/main.jsx" },
  outdir: out,
  bundle: true,
  minify: true,
  write: false,
  metafile: true,
  format: "iife",
  jsx: "automatic",
  target: ["chrome123", "firefox121", "safari17.5"],
  define: { "process.env.NODE_ENV": '"production"' },
  legalComments: "none",
  logLevel: "info",
  plugins: [finish],
};

if (process.argv.includes("--watch")) await (await esbuild.context(options)).watch();
else await esbuild.build(options);
