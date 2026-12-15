// Checks that the browser model reproduces the notebook's predictions.
// Usage: node tests/parity.test.mjs [model_dir]   (default: web/model)
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { RunwayModel } from "../web/lib/runway-model.js";
import { minhash } from "../web/lib/minhash.js";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const dir = process.argv[2] || join(root, "web", "model");
const model = new RunwayModel(JSON.parse(readFileSync(join(dir, "runway_model.json"), "utf8")));
const parity = JSON.parse(readFileSync(join(dir, "parity.json"), "utf8"));

let maxText = 0;
let maxProba = 0;
parity.inputs.forEach((row, i) => {
  maxText = Math.max(maxText, Math.abs(model.textScore(row.Description) - parity.text_score[i]));
  const { proba } = model.predict(row);
  proba.forEach((p, k) => { maxProba = Math.max(maxProba, Math.abs(p - parity.proba[i][k])); });
});

let mhMismatch = 0;
for (const { text, sig } of parity.minhash || []) {
  const js = minhash(text);
  if (JSON.stringify(js) !== JSON.stringify(sig)) mhMismatch++;
}

console.log(`rows=${parity.inputs.length} max|text diff|=${maxText.toExponential(2)} ` +
  `max|proba diff|=${maxProba.toExponential(2)} minhash mismatches=${mhMismatch}/${(parity.minhash || []).length}`);
if (maxProba > 1e-6 || maxText > 1e-6 || mhMismatch > 0) {
  console.error("PARITY FAILED");
  process.exit(1);
}
console.log("PARITY OK");
