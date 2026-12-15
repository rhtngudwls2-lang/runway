// 64-value MinHash over character 5-grams of normalised text. Identical to notebook section 11,
// so the duplicate threshold measured on the starter data applies unchanged in the Worker.
import { tokenize, codePoints } from "./runway-model.js";

export const MH_K = 64;
export const MH_SHINGLE = 5;
export const MH_MIN_CHARS = 80;
const SEEDS = Array.from({ length: MH_K }, (_, i) => Math.imul(0x9e3779b1, i + 1) >>> 0);

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

const encoder = new TextEncoder();

export function crc32(str) {
  let c = 0xffffffff;
  for (const b of encoder.encode(str)) c = CRC_TABLE[(c ^ b) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function mix32(x, seed) {
  let h = (x ^ seed) >>> 0;
  h = Math.imul(h, 0x85ebca6b) >>> 0;
  h = (h ^ (h >>> 13)) >>> 0;
  h = Math.imul(h, 0xc2b2ae35) >>> 0;
  return (h ^ (h >>> 16)) >>> 0;
}

export function minhash(text) {
  const norm = tokenize(text).join(" ");
  const cps = codePoints(norm);
  if (cps.length < MH_MIN_CHARS) return null;
  const shingles = new Set();
  for (let i = 0; i + MH_SHINGLE <= cps.length; i++) shingles.add(cps.slice(i, i + MH_SHINGLE).join(""));
  const base = Array.from(shingles, crc32);
  return SEEDS.map((seed) => {
    let mn = 0xffffffff;
    for (const x of base) {
      const h = mix32(x, seed);
      if (h < mn) mn = h;
    }
    return mn;
  });
}

export function similarity(a, b) {
  if (!a || !b) return 0;
  let same = 0;
  for (let i = 0; i < MH_K; i++) if (a[i] === b[i]) same++;
  return same / MH_K;
}
