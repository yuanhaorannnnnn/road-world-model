import { build } from "esbuild";
import { readFileSync } from "node:fs";

const license = readFileSync("node_modules/three/LICENSE", "utf8");
const common = {
  bundle: true,
  minify: true,
  legalComments: "inline",
  logLevel: "info",
  banner: { js: "/*! Three.js\n" + license + "\n*/" },
};
await build({
  ...common,
  entryPoints: ["viewer.js", "observation.js", "survey.js", "actor.js", "district.js"],
  format: "esm",
  splitting: true,
  entryNames: "[name].bundle",
  chunkNames: "chunks/[name]-[hash]",
  outdir: ".",
  define: { ROADWORLD_OFFLINE: "false" },
});
// Same projection and registration in a standalone file. Do not include
// the learned renderer, the model, or a dependency on a running HTTP host.
await build({
  ...common,
  stdin: {
    contents: 'import { mountWorld } from "./viewer.js"; window.mountRoadworld = mountWorld;',
    resolveDir: process.cwd(),
  },
  format: "iife",
  outfile: "offline.bundle.js",
  define: { ROADWORLD_OFFLINE: "true" },
});
