// Runway browser model: feature engineering, TF-IDF text score, LightGBM tree walk,
// care budget and what-if ranking. Mirrors notebook sections 3, 8, 9 and 12.

const CAT = new Set(["Breed1", "State", "Color1"]);
const BREED_MIXED = 307;

export function codePoints(s) {
  return Array.from(s || "");
}

export function tokenize(text) {
  const m = String(text || "").toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
  return m.filter((t) => codePoints(t).length >= 2);
}

export function makeFeatures(p) {
  const num = (k) => {
    const v = Number(p[k]);
    return Number.isFinite(v) ? v : 0;
  };
  const f = {};
  for (const k of ["Breed1", "State", "Color1", "Type", "Age", "Breed2", "Gender", "Color2", "Color3",
    "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee",
    "VideoAmt", "PhotoAmt"]) f[k] = num(k);
  for (const k of CAT) f[k] = Math.trunc(f[k]);
  f.is_mixed = f.Breed1 === BREED_MIXED || (f.Breed2 > 0 && f.Breed2 !== f.Breed1) ? 1 : 0;
  f.n_colors = (f.Color1 > 0) + (f.Color2 > 0) + (f.Color3 > 0);
  f.fee_per_pet = f.Fee / Math.max(f.Quantity, 1);
  f.has_name = String(p.Name || "").trim() !== "" ? 1 : 0;
  const desc = String(p.Description || "");
  const cps = codePoints(desc);
  f.desc_chars = cps.length;
  const trimmed = desc.trim();
  f.desc_words = trimmed === "" ? 0 : trimmed.split(/\s+/).length;
  f.desc_nonlatin = cps.length ? cps.filter((c) => c.codePointAt(0) > 127).length / cps.length : 0;
  return f;
}

function walk(tree, x) {
  let i = tree.r;
  while (i >= 0) {
    const [feat, thr, left, right, defaultLeft, missingType, isCat] = tree.n[i];
    let v = x[feat];
    if (isCat) {
      if (Number.isNaN(v) || v < 0) i = right;
      else i = thr.includes(Math.trunc(v)) ? left : right;
      continue;
    }
    if (Number.isNaN(v) && missingType !== 2) v = 0;
    if ((missingType === 1 && v === 0) || (missingType === 2 && Number.isNaN(v))) i = defaultLeft ? left : right;
    else i = v <= thr ? left : right;
  }
  return tree.l[-i - 1];
}

export class RunwayModel {
  constructor(json) {
    this.m = json;
    this.k = json.num_class;
    this.termIndex = new Map(json.text.terms.map((t, i) => [t, i]));
  }

  textScore(description) {
    const counts = new Map();
    for (const t of tokenize(description)) {
      const j = this.termIndex.get(t);
      if (j !== undefined) counts.set(j, (counts.get(j) || 0) + 1);
    }
    const { idf, coef, intercept } = this.m.text;
    let norm = 0;
    const w = [];
    for (const [j, c] of counts) {
      const v = (1 + Math.log(c)) * idf[j];
      w.push([j, v]);
      norm += v * v;
    }
    norm = Math.sqrt(norm);
    let s = intercept;
    if (norm > 0) for (const [j, v] of w) s += coef[j] * (v / norm);
    return s;
  }

  vector(profile) {
    const f = makeFeatures(profile);
    f.text_score = this.textScore(profile.Description);
    return this.m.features.map((name) => f[name]);
  }

  predict(profile) {
    const x = this.vector(profile);
    const raw = new Array(this.k).fill(0);
    this.m.trees.forEach((t, i) => { raw[i % this.k] += walk(t, x); });
    const mx = Math.max(...raw);
    const e = raw.map((r) => Math.exp(r - mx));
    const z = e.reduce((a, b) => a + b, 0);
    const proba = e.map((v) => v / z);
    const days = this.m.bands.days;
    const expectedDays = proba.reduce((a, p, i) => a + p * days[i], 0);
    const likely = proba.indexOf(Math.max(...proba));
    return { proba, expectedDays, likely, likelyLabel: this.m.bands.labels[likely], p100: proba[this.k - 1] };
  }

  budget(profile, prediction, costs = this.m.costs_rm) {
    const sp = Number(profile.Type) === 1 ? "dog" : "cat";
    const qty = Math.max(1, Number(profile.Quantity) || 1);
    const daily = costs.daily[sp];
    const items = [];
    const need = (field, key, label) => {
      if (Number(profile[field]) !== 1) items.push({ label, rm: costs[key][sp] * qty });
    };
    need("Vaccinated", "vaccination", "Vaccination");
    need("Dewormed", "deworming", "Deworming");
    need("Sterilized", "sterilization", "Sterilisation");
    const hc = costs.health_check[String(Number(profile.Health) || 1)] || 0;
    if (hc > 0) items.push({ label: "Vet check for injury", rm: hc });
    const careRm = prediction.expectedDays * daily * qty;
    const oneOff = items.reduce((a, b) => a + b.rm, 0);
    return { daily, qty, careRm, oneOff, items, goalRm: careRm + oneOff, dailyTotal: daily * qty };
  }

  whatIfs(profile, costs = this.m.costs_rm) {
    const base = this.predict(profile);
    const sp = Number(profile.Type) === 1 ? "dog" : "cat";
    const qty = Math.max(1, Number(profile.Quantity) || 1);
    const daily = costs.daily[sp] * qty;
    const options = [];
    const add = (label, eligible, change, fixCost) => {
      if (!eligible) return;
      const p = this.predict({ ...profile, ...change });
      const daysSaved = base.expectedDays - p.expectedDays;
      if (daysSaved <= 0.05) return;
      options.push({ label, daysSaved, careSavedRm: daysSaved * daily, fixCostRm: fixCost,
        p100Change: p.p100 - base.p100 });
    };
    const photos = Number(profile.PhotoAmt) || 0;
    add(`Add photos (${photos} → 5)`, photos < 5, { PhotoAmt: 5 }, 0);
    add("Add a short video", Number(profile.VideoAmt) === 0, { VideoAmt: 1 }, 0);
    add("Vaccinate", Number(profile.Vaccinated) !== 1, { Vaccinated: 1 }, costs.vaccination[sp] * qty);
    add("Deworm", Number(profile.Dewormed) !== 1, { Dewormed: 1 }, costs.deworming[sp] * qty);
    add("Sterilise", Number(profile.Sterilized) !== 1, { Sterilized: 1 }, costs.sterilization[sp] * qty);
    add("Waive the adoption fee", Number(profile.Fee) > 0, { Fee: 0 }, Number(profile.Fee) || 0);
    return options.sort((a, b) => b.daysSaved - a.daysSaved);
  }
}
