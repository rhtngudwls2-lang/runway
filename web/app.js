import { RunwayModel } from "./lib/runway-model.js";
import { connectApi } from "./lib/api.js";

const cfg = window.RUNWAY_CONFIG;
const view = document.getElementById("view");
const $ = (sel, root = document) => root.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const rm = (x) => `RM ${Math.round(x).toLocaleString("en-MY")}`;
const pct = (x) => `${Math.round(100 * x)}%`;
const cap = (s) => String(s || "").charAt(0).toUpperCase() + String(s || "").slice(1);

const state = {
  model: null, metrics: null, api: null, costs: null, lastPlan: null,
  creatorId: localStorage.getItem("runway.creator") || crypto.randomUUID(),
  pro: localStorage.getItem("runway.pro") === "1",
  rescuer: localStorage.getItem("runway.rescuer") === "1",
};
localStorage.setItem("runway.creator", state.creatorId);

const YES_NO = [[1, "Yes"], [2, "No"], [3, "Not sure"]];
const EXAMPLE = { Name: "Comot", Type: 2, Age: 3, Breed1: 266, Breed2: 0, Gender: 2, Color1: 1, Color2: 7, Color3: 0,
  MaturitySize: 2, FurLength: 1, Vaccinated: 2, Dewormed: 1, Sterilized: 2, Health: 1, Quantity: 1, Fee: 0,
  State: 41326, PhotoAmt: 2, VideoAmt: 0,
  Description: "Comot was found alone near a wet market, about 3 months old. She is dewormed, uses the litter box " +
    "and purrs the moment you pick her up. Shy with dogs. Looking for an indoor home." };

async function boot() {
  try {
    const [m, metrics] = await Promise.all([
      fetch("model/runway_model.json").then((r) => { if (!r.ok) throw new Error("model"); return r.json(); }),
      fetch("model/metrics.json").then((r) => (r.ok ? r.json() : null)).catch(() => null),
    ]);
    state.model = new RunwayModel(m);
    state.metrics = metrics;
    state.costs = JSON.parse(localStorage.getItem("runway.costs") || "null") || structuredClone(m.costs_rm);
  } catch {
    view.innerHTML = `<section class="card"><h1>Model files missing</h1><p>Copy <code>runway_model.json</code>,
      <code>metrics.json</code> and <code>parity.json</code> from the notebook output into <code>web/model/</code>.</p></section>`;
    return;
  }
  state.api = await connectApi(cfg);
  $("#mode-badge").textContent = state.api.mode === "remote" ? "sandbox payments" : "browser sandbox";
  $("#mode-badge").title = state.api.mode === "remote"
    ? "Campaigns are stored by the Runway Worker; payments are simulated."
    : "No API configured: campaigns and simulated payments are kept in this browser only.";
  window.addEventListener("hashchange", route);
  route();
}

function route() {
  const [, page, arg] = (location.hash || "#/plan").split("/");
  document.querySelectorAll("[data-nav]").forEach((a) => a.classList.toggle("active", a.dataset.nav === page));
  const pages = { plan: renderPlan, campaigns: renderCampaigns, c: () => renderCampaign(arg), model: renderModelCard, about: renderAbout };
  (pages[page] || renderPlan)();
  view.focus({ preventScroll: true });
}

/* ---------- Plan ---------- */

function options(list, selected) {
  return list.map(([v, label]) => `<option value="${esc(v)}"${String(v) === String(selected) ? " selected" : ""}>${esc(label)}</option>`).join("");
}

function breedOptions(type, selected, allowNone) {
  const list = state.model.m.labels.breeds.filter((b) => Number(b[2]) === Number(type)).map((b) => [b[0], b[1]]);
  list.sort((a, b) => (a[0] === 307 ? -1 : b[0] === 307 ? 1 : a[1].localeCompare(b[1])));
  return options(allowNone ? [[0, "None"], ...list] : list, selected);
}

function renderPlan() {
  const p = JSON.parse(sessionStorage.getItem("runway.form") || "null") || EXAMPLE;
  const L = state.model.m.labels;
  const colors = L.colors.map((c) => [c[0], c[1]]);
  view.innerHTML = `
  <section class="hero">
    <h1>How long will this pet wait, and what will the wait cost?</h1>
    <p>Fill in the listing. Runway predicts the wait in your browser, turns it into a care budget you can raise, and
      shows which listing fixes are linked to shorter waits.</p>
  </section>
  <div class="grid">
    <form id="plan-form" class="card form" autocomplete="off">
      <h2>Listing</h2>
      <div class="row">
        <label>Name<input name="Name" value="${esc(p.Name)}" maxlength="40"></label>
        <label>Species<select name="Type">${options([[1, "Dog"], [2, "Cat"]], p.Type)}</select></label>
        <label>Age (months)<input name="Age" type="number" min="0" max="255" value="${esc(p.Age)}"></label>
      </div>
      <div class="row">
        <label>Primary breed<select name="Breed1">${breedOptions(p.Type, p.Breed1)}</select></label>
        <label>Second breed<select name="Breed2">${breedOptions(p.Type, p.Breed2, true)}</select></label>
        <label>Gender<select name="Gender">${options([[1, "Male"], [2, "Female"], [3, "Mixed group"]], p.Gender)}</select></label>
      </div>
      <div class="row">
        <label>Colour 1<select name="Color1">${options(colors, p.Color1)}</select></label>
        <label>Colour 2<select name="Color2">${options([[0, "None"], ...colors], p.Color2)}</select></label>
        <label>Colour 3<select name="Color3">${options([[0, "None"], ...colors], p.Color3)}</select></label>
      </div>
      <div class="row">
        <label>Size when grown<select name="MaturitySize">${options([[1, "Small"], [2, "Medium"], [3, "Large"], [4, "Extra large"], [0, "Not sure"]], p.MaturitySize)}</select></label>
        <label>Fur<select name="FurLength">${options([[1, "Short"], [2, "Medium"], [3, "Long"], [0, "Not sure"]], p.FurLength)}</select></label>
        <label>Health<select name="Health">${options([[1, "Healthy"], [2, "Minor injury"], [3, "Serious injury"]], p.Health)}</select></label>
      </div>
      <div class="row">
        <label>Vaccinated<select name="Vaccinated">${options(YES_NO, p.Vaccinated)}</select></label>
        <label>Dewormed<select name="Dewormed">${options(YES_NO, p.Dewormed)}</select></label>
        <label>Sterilised<select name="Sterilized">${options(YES_NO, p.Sterilized)}</select></label>
      </div>
      <div class="row">
        <label>Animals in listing<input name="Quantity" type="number" min="1" max="20" value="${esc(p.Quantity)}"></label>
        <label>Adoption fee (RM)<input name="Fee" type="number" min="0" max="3000" value="${esc(p.Fee)}"></label>
        <label>State<select name="State">${options(L.states.map((s) => [s[0], s[1]]), p.State)}</select></label>
      </div>
      <div class="row">
        <label>Photos<input name="PhotoAmt" type="number" min="0" max="30" value="${esc(p.PhotoAmt)}"></label>
        <label>Videos<input name="VideoAmt" type="number" min="0" max="8" value="${esc(p.VideoAmt)}"></label>
        <span></span>
      </div>
      <label>Description<textarea name="Description" rows="5" maxlength="4000">${esc(p.Description)}</textarea></label>
      <details class="costs">
        <summary>Your unit costs (RM)</summary>
        <div class="row">
          <label>Daily care, dog<input data-cost="daily.dog" type="number" min="0" step="0.5" value="${state.costs.daily.dog}"></label>
          <label>Daily care, cat<input data-cost="daily.cat" type="number" min="0" step="0.5" value="${state.costs.daily.cat}"></label>
          <label>Vaccination, dog<input data-cost="vaccination.dog" type="number" min="0" value="${state.costs.vaccination.dog}"></label>
        </div>
        <div class="row">
          <label>Vaccination, cat<input data-cost="vaccination.cat" type="number" min="0" value="${state.costs.vaccination.cat}"></label>
          <label>Sterilisation, dog<input data-cost="sterilization.dog" type="number" min="0" value="${state.costs.sterilization.dog}"></label>
          <label>Sterilisation, cat<input data-cost="sterilization.cat" type="number" min="0" value="${state.costs.sterilization.cat}"></label>
        </div>
        <p class="hint">Defaults are rough assumptions. Replace them with your vet's prices; they are saved in this browser.</p>
      </details>
      <div class="actions"><button type="button" class="ghost" id="example">Reset to example</button></div>
    </form>
    <div id="results" aria-live="polite"></div>
  </div>`;
  const form = $("#plan-form");
  const update = () => {
    const prof = readForm(form);
    sessionStorage.setItem("runway.form", JSON.stringify(prof));
    renderResults(prof);
  };
  form.addEventListener("input", (e) => {
    if (e.target.dataset.cost) {
      const [k, sp] = e.target.dataset.cost.split(".");
      state.costs[k][sp] = Math.max(0, Number(e.target.value) || 0);
      localStorage.setItem("runway.costs", JSON.stringify(state.costs));
    }
    update();
  });
  form.Type.addEventListener("change", () => {
    form.Breed1.innerHTML = breedOptions(form.Type.value, form.Type.value === "1" ? 307 : 266);
    form.Breed2.innerHTML = breedOptions(form.Type.value, 0, true);
    update();
  });
  $("#example").addEventListener("click", () => { sessionStorage.removeItem("runway.form"); renderPlan(); });
  update();
}

function readForm(form) {
  const fd = new FormData(form);
  const p = Object.fromEntries(fd.entries());
  for (const k of Object.keys(p)) if (!["Name", "Description"].includes(k)) p[k] = Number(p[k]) || 0;
  p.Quantity = Math.max(1, p.Quantity);
  return p;
}

function renderResults(prof) {
  const pred = state.model.predict(prof);
  const budget = state.model.budget(prof, pred, state.costs);
  const fixes = state.model.whatIfs(prof, state.costs);
  state.lastPlan = { prof, pred, budget, fixes };
  const labels = state.model.m.bands.labels;
  const proUnlocked = state.pro || state.rescuer;
  const shownFixes = proUnlocked ? fixes : fixes.slice(0, 1);
  const bars = pred.proba.map((p, i) => `
    <div class="bar-row${i === pred.likely ? " likely" : ""}">
      <span>${esc(labels[i])}</span><div class="bar"><i style="width:${(100 * p).toFixed(1)}%"></i></div><b>${pct(p)}</b>
    </div>`).join("");
  const items = budget.items.map((it) => `<li><span>${esc(it.label)}</span><b>${rm(it.rm)}</b></li>`).join("");
  const fixRows = shownFixes.map((f) => `
    <li><div><b>${esc(f.label)}</b><small>${f.fixCostRm > 0 ? `costs about ${rm(f.fixCostRm)}` : "no cost"}</small></div>
      <div class="num">−${f.daysSaved.toFixed(1)} days<small>≈ ${rm(f.careSavedRm)} less care</small></div></li>`).join("");
  $("#results").innerHTML = `
    <section class="card">
      <h2>Predicted wait</h2>
      <p class="big">Most likely <strong>${esc(pred.likelyLabel)}</strong></p>
      <div class="bars">${bars}</div>
      <p class="hint">Expected wait about ${Math.round(pred.expectedDays)} days. Chance of still waiting after 100 days: ${pct(pred.p100)}.
        Predictions are coarse: treat them as a planning range, not a promise.</p>
    </section>
    <section class="card goal">
      <h2>Runway goal</h2>
      <p class="big">${rm(budget.goalRm)}</p>
      <ul class="lines">
        <li><span>Care: ${Math.round(pred.expectedDays)} days × ${rm(budget.daily)}${budget.qty > 1 ? ` × ${budget.qty}` : ""}</span><b>${rm(budget.careRm)}</b></li>
        ${items}
      </ul>
      <button type="button" id="create">Create campaign for ${esc(prof.Name || "this pet")}</button>
    </section>
    <section class="card">
      <h2>Listing fixes</h2>
      ${fixes.length ? `<ul class="fixes">${fixRows}</ul>` : `<p>No single change improves this listing's prediction.</p>`}
      <p class="hint">Listings like this one with these changes waited less in the 2018-2019 data. These are associations, not guarantees.</p>
      ${proUnlocked ? proPanel(prof) : `
        <div class="pro-cta">
          <p><b>Runway Pro</b>: ${fixes.length > 1 ? `all ${fixes.length} ranked fixes` : "the full fix list"}, a description checklist and a printable poster.
            Pay what you want from RM 5; it goes to the shelter pool.</p>
          <div class="actions">
            <button type="button" id="buy-pro">Unlock Pro</button>
            <label class="inline"><input type="checkbox" id="rescuer"> I'm a registered rescuer (Pro is free)</label>
          </div>
        </div>`}
    </section>`;
  $("#create").addEventListener("click", () => createCampaign());
  $("#buy-pro")?.addEventListener("click", buyPro);
  $("#rescuer")?.addEventListener("change", (e) => {
    state.rescuer = e.target.checked;
    localStorage.setItem("runway.rescuer", state.rescuer ? "1" : "0");
    renderResults(prof);
  });
  $("#print-poster")?.addEventListener("click", () => printPoster());
}

function checklist(prof) {
  const d = String(prof.Description || "").toLowerCase();
  const words = d.trim() ? d.trim().split(/\s+/).length : 0;
  const has = (re) => re.test(d);
  return [
    [words >= 40, `At least 40 words (now ${words})`],
    [has(/vaccin|deworm|spay|neuter|steril|vet|vaksin|sihat/), "Mentions health or vet status"],
    [has(/friendly|playful|calm|gentle|shy|active|manja|purr|cuddl|loves/), "Describes personality"],
    [has(/indoor|kid|child|dog|cat|apartment|garden|house|home/), "Says what kind of home suits"],
    [Number(prof.PhotoAmt) >= 5, "Five or more photos"],
  ];
}

function proPanel(prof) {
  return `<div class="pro">
    <h3>Description checklist</h3>
    <ul class="check">${checklist(prof).map(([ok, t]) => `<li class="${ok ? "ok" : "todo"}">${esc(t)}</li>`).join("")}</ul>
    <button type="button" class="ghost" id="print-poster">Print poster</button>
  </div>`;
}

function printPoster(campaign) {
  const plan = state.lastPlan;
  const name = campaign?.pet?.name || plan?.prof?.Name || "This pet";
  const goal = campaign?.goalRm ?? plan?.budget?.goalRm ?? 0;
  const link = campaign ? `${location.origin}${location.pathname}#/c/${campaign.id}` : location.href;
  const w = window.open("", "_blank");
  if (!w) return;
  w.document.write(`<!DOCTYPE html><title>${esc(name)}</title><style>
    body{font-family:system-ui,sans-serif;margin:40px;color:#1d2b26}h1{font-size:56px;margin:0 0 10px}
    .goal{font-size:28px;margin:20px 0}.box{border:3px solid #205b4a;border-radius:16px;padding:28px}
    .link{font-size:18px;word-break:break-all;color:#205b4a}</style>
    <div class="box"><h1>Help ${esc(name)} wait well</h1>
    <p class="goal">Runway goal: <b>${rm(goal)}</b> for food and vet care until adoption.</p>
    <p>Every ringgit is released to the rescuer only against vet receipts or care claims.</p>
    <p class="link">${esc(link)}</p></div><script>window.print()<\/script>`);
  w.document.close();
}

/* ---------- Dialog + Turnstile ---------- */

let turnstileReady = null;
function loadTurnstile() {
  if (state.api.mode !== "remote") return Promise.resolve(null);
  turnstileReady ??= new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
    s.onload = () => resolve(window.turnstile);
    s.onerror = () => reject(new Error("Bot check could not load"));
    document.head.appendChild(s);
  });
  return turnstileReady;
}

function dialog({ title, body, okLabel = "Confirm", onOk }) {
  const ov = $("#overlay");
  $("#dialog-title").textContent = title;
  $("#dialog-body").innerHTML = body;
  $("#dialog-error").textContent = "";
  $("#dialog-ok").textContent = okLabel;
  const slot = $("#turnstile-slot");
  slot.innerHTML = "";
  ov.hidden = false;
  let token = null;
  loadTurnstile().then((ts) => {
    if (ts) ts.render(slot, { sitekey: cfg.turnstileSiteKey, callback: (t) => { token = t; } });
  }).catch((e) => { $("#dialog-error").textContent = e.message; });
  const close = () => { ov.hidden = true; $("#dialog-ok").onclick = null; };
  $("#dialog-cancel").onclick = close;
  $("#dialog-ok").onclick = async () => {
    $("#dialog-ok").disabled = true;
    try {
      if (state.api.mode === "remote" && !token) throw new Error("Please complete the bot check.");
      await onOk(token);
      close();
    } catch (e) {
      $("#dialog-error").textContent = e.message;
    } finally {
      $("#dialog-ok").disabled = false;
    }
  };
}

function buyPro() {
  dialog({
    title: "Unlock Runway Pro",
    body: `<label>Pay what you want (RM)<input id="pro-amt" type="number" min="5" max="100" value="6"></label>
      <p class="hint">Sandbox checkout: no card is charged. In production this goes to the PetFinder.my shelter pool.</p>`,
    okLabel: "Pay (sandbox)",
    onOk: async (token) => {
      const amountRm = Number($("#pro-amt").value);
      const { receipt } = await state.api.checkout({ kind: "pro", amountRm, turnstileToken: token });
      state.pro = true;
      localStorage.setItem("runway.pro", "1");
      toast(`Pro unlocked. Sandbox receipt ${receipt.id}`);
      if (state.lastPlan) renderResults(state.lastPlan.prof);
    },
  });
}

function createCampaign() {
  const { prof, pred, budget } = state.lastPlan;
  const fixesApplied = Number(prof.Vaccinated) === 1 && Number(prof.Dewormed) === 1;
  dialog({
    title: `Create a campaign for ${prof.Name || "this pet"}`,
    body: `<p>Goal <b>${rm(budget.goalRm)}</b>: ${Math.round(pred.expectedDays)} days of care plus ${rm(budget.oneOff)} one-off vet costs.</p>
      <p class="hint">${fixesApplied ? "Vaccinated and dewormed: donations are eligible for the sponsor match." :
        "Vaccinate and deworm to make donations eligible for the sponsor match."}
      The description is checked against other rescuers' campaigns; close copies are held for review.</p>`,
    okLabel: "Create",
    onOk: async (token) => {
      const out = await state.api.createCampaign({
        creatorId: state.creatorId, turnstileToken: token, description: prof.Description,
        goalRm: budget.goalRm, oneOffRm: budget.oneOff, dailyRm: budget.dailyTotal, expectedDays: pred.expectedDays,
        fixesApplied,
        pet: { name: prof.Name || "Unnamed", species: Number(prof.Type) === 1 ? "dog" : "cat", ageMonths: prof.Age,
          quantity: prof.Quantity, likelyBand: pred.likelyLabel,
          state: (state.model.m.labels.states.find((s) => Number(s[0]) === Number(prof.State)) || [0, ""])[1] },
      });
      const mine = JSON.parse(localStorage.getItem("runway.mine") || "[]");
      mine.push(out.campaign.id);
      localStorage.setItem("runway.mine", JSON.stringify(mine));
      if (out.heldReason) toast(`Held for review: ${out.heldReason}`);
      location.hash = `#/c/${out.campaign.id}`;
    },
  });
}

/* ---------- Campaigns ---------- */

function campaignCard(c) {
  const total = c.raisedRm + c.matchedRm;
  const progress = c.goalRm > 0 ? Math.min(1, total / c.goalRm) : 0;
  return `<a class="card campaign" href="#/c/${esc(c.id)}">
    <h3>${esc(c.pet.name)} <small>${esc(cap(c.pet.species))}, ${esc(c.pet.ageMonths)} mo${c.pet.state ? `, ${esc(c.pet.state)}` : ""}</small></h3>
    <div class="bar"><i style="width:${(100 * progress).toFixed(1)}%"></i></div>
    <p>${rm(total)} of ${rm(c.goalRm)} · ${Math.floor(c.fundedDays)} days of care funded</p></a>`;
}

async function renderCampaigns() {
  view.innerHTML = `<section class="hero"><h1>Campaigns</h1><p>Each goal is a predicted wait turned into days of care.</p></section>
    <div id="list" class="cards"><p>Loading…</p></div>`;
  try {
    const { campaigns } = await state.api.listCampaigns();
    $("#list").innerHTML = campaigns.length ? campaigns.map(campaignCard).join("")
      : `<p>No campaigns yet. <a href="#/plan">Plan the first one.</a></p>`;
  } catch (e) {
    $("#list").innerHTML = `<p class="error">${esc(e.message)}</p>`;
  }
}

async function renderCampaign(id) {
  view.innerHTML = `<p>Loading…</p>`;
  let c;
  let sponsor = null;
  try {
    [{ campaign: c }, sponsor] = await Promise.all([state.api.getCampaign(id), state.api.sponsor().catch(() => null)]);
  } catch (e) {
    view.innerHTML = `<section class="card"><p class="error">${esc(e.message)}</p></section>`;
    return;
  }
  const total = c.raisedRm + c.matchedRm;
  const progress = c.goalRm > 0 ? Math.min(1, total / c.goalRm) : 0;
  const daysGoal = Math.round(c.expectedDays);
  const isCreator = state.api.isCreator(c.id, state.creatorId);
  view.innerHTML = `
  <div class="grid">
    <section class="card">
      <p class="eyebrow">${c.status === "active" ? "Campaign" : "Held for review"}</p>
      <h1>${esc(c.pet.name)}</h1>
      <p>${esc(cap(c.pet.species))}, ${esc(c.pet.ageMonths)} months${c.pet.state ? `, ${esc(c.pet.state)}` : ""}. Predicted wait: most likely
        <b>${esc(c.pet.likelyBand)}</b>, about ${daysGoal} days.</p>
      <div class="bar big-bar"><i style="width:${(100 * progress).toFixed(1)}%"></i></div>
      <p class="big">${rm(total)} <small>of ${rm(c.goalRm)}</small></p>
      <p>${Math.floor(c.fundedDays)} of ${daysGoal} days of care funded, after ${rm(c.oneOffRm)} of one-off vet costs.
        ${c.matchedRm > 0 ? `Includes ${rm(c.matchedRm)} sponsor match.` : ""}</p>
      ${c.status === "active" ? `
      <div class="donate">
        ${[10, 25, 50].map((a) => `<button type="button" data-amt="${a}">${rm(a)}</button>`).join("")}
        <button type="button" class="ghost" data-amt="custom">Other</button>
      </div>
      <p class="hint">${c.matchEligible && sponsor ? `Sponsor match active: ${rm(sponsor.remainingRm)} left in the sandbox pool.` :
        "Sponsor match applies once the pet is vaccinated and dewormed."}</p>` :
      `<p class="error">This description closely matches another creator's campaign. Donations open after review.</p>`}
      <button type="button" class="ghost" id="poster">Print poster</button>
    </section>
    <section class="card">
      <h2>Where the money goes</h2>
      <ol class="flow">
        <li>Your gift is held by the platform (simulated here).</li>
        <li>The rescuer draws it down with vet receipts, or weekly care claims capped at days elapsed × daily cost.</li>
        <li>If ${esc(c.pet.name)} is adopted before it is used, the balance goes to the shelter pool.</li>
      </ol>
      <h3>Recent gifts</h3>
      <ul class="lines">${(c.recent || []).map((r) => `<li><span>${new Date(r.at).toLocaleString()}</span><b>${rm(r.amountRm)}</b></li>`).join("") || "<li>None yet</li>"}</ul>
      ${isCreator ? `
      <h3>Claim funds (creator)</h3>
      <form id="claim" class="row">
        <label>Amount (RM)<input name="amountRm" type="number" min="1" value="20"></label>
        <label>Type<select name="kind"><option value="receipt">Vet receipt</option><option value="care">Daily care</option></select></label>
        <button type="submit">Submit claim</button>
      </form>
      <p class="hint">Claimed so far: ${rm(c.claimedRm)}.</p>` : ""}
    </section>
  </div>`;
  view.querySelectorAll("[data-amt]").forEach((b) => b.addEventListener("click", () => donate(c, b.dataset.amt)));
  $("#poster").addEventListener("click", () => printPoster(c));
  $("#claim")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    try {
      await state.api.claim(c.id, { creatorId: state.creatorId, amountRm: Number(fd.get("amountRm")), kind: fd.get("kind") });
      toast("Claim approved (sandbox)");
      renderCampaign(c.id);
    } catch (err) { toast(err.message, true); }
  });
}

function donate(c, amt) {
  dialog({
    title: `Give to ${c.pet.name}'s runway`,
    body: `<label>Amount (RM)<input id="don-amt" type="number" min="5" max="1000" value="${amt === "custom" ? 20 : amt}"></label>
      <label class="inline"><input type="checkbox" id="pool-ok"> If ${esc(c.pet.name)} is adopted before my gift is used,
        it may go to the shelter pool.</label>
      <p class="hint">Sandbox checkout: no card is charged and no card details are collected.</p>`,
    okLabel: "Give (sandbox)",
    onOk: async (token) => {
      if (!$("#pool-ok").checked) throw new Error("Please accept how unused funds are handled.");
      const { receipt } = await state.api.checkout({ kind: "donation", campaignId: c.id,
        amountRm: Number($("#don-amt").value), turnstileToken: token });
      toast(`Thank you. Sandbox receipt ${receipt.id}${receipt.matchRm ? `, matched ${rm(receipt.matchRm)}` : ""}`);
      renderCampaign(c.id);
    },
  });
}

/* ---------- Model card ---------- */

const fmt = (v) => (typeof v === "number" ? v.toLocaleString("en-US", { maximumFractionDigits: 4 }) : v);

function table(rows, cols) {
  return `<div class="table-wrap"><table><thead><tr>${cols.map((c) => `<th>${esc(c[1])}</th>`).join("")}</tr></thead><tbody>
    ${rows.map((r) => `<tr>${cols.map(([k, , f]) => `<td>${esc(f ? f(r[k], r) : fmt(r[k]))}</td>`).join("")}</tr>`).join("")}
    </tbody></table></div>`;
}

function renderModelCard() {
  const M = state.metrics;
  if (!M) { view.innerHTML = `<section class="card"><p>metrics.json not found.</p></section>`; return; }
  const f3 = (x) => (typeof x === "number" ? x.toFixed(3) : x);
  const f1 = (x) => (typeof x === "number" ? x.toFixed(1) : x);
  const res = Object.entries(M.results).map(([name, r]) => ({ name, ...r }));
  const checks = [
    { name: "Deployed, grouped by rescuer", ...M.results["LightGBM (tabular + text) - deployed"] },
    { name: "Same pipeline, random split", ...M.leakage_random_cv },
    { name: "+ rescuer listing count", ...M.ablation_rescuer_volume },
  ];
  const metricCols = [["name", "Model"], ["qwk_argmax", "QWK", f3], ["logloss", "Log loss", f3], ["mae_days", "MAE (days)", f1], ["brier_100d", "Brier 100+ days", f3]];
  const s = M.simulation;
  view.innerHTML = `
  <section class="hero"><h1>Model card</h1>
    <p>Every number here is read from <code>metrics.json</code>, written by the Kaggle notebook that trained the model this page runs.
    ${cfg.notebookUrl ? `<a href="${esc(cfg.notebookUrl)}">Open the notebook</a>.` : ""}</p></section>
  <section class="card"><h2>Validation: 5-fold GroupKFold by rescuer</h2>${table(res, metricCols)}
    <p class="hint">${M.eda.n_listings.toLocaleString()} listings from ${M.eda.n_rescuers.toLocaleString()} rescuers. The top 10 rescuers posted
      ${pct(M.eda.top10_rescuer_share)} of listings, which is why validation is grouped.</p></section>
  <section class="card"><h2>Honesty checks</h2>${table(checks, metricCols)}
    <p class="hint">The random split leaks rescuer style between folds. The rescuer listing count is only available inside an integrated add-on.
      Calibration error for the 100+ day band: ${f3(M.ece_100d)}.</p></section>
  <section class="card"><h2>Segments</h2>${table(M.segments, [["segment", "Segment"], ["value", "Value"], ["n", "n"], ["qwk", "QWK", f3], ["logloss", "Log loss", f3], ["mae_days", "MAE (days)", f1]])}</section>
  <section class="card"><h2>What-if associations</h2>${table(M.what_if, [["change", "Change"], ["n_eligible", "Eligible listings"], ["mean_days_saved", "Mean days saved", f1], ["share_improved", "Share improved", pct]])}</section>
  <section class="card"><h2>Pawpularity flags</h2>${table(M.pawpularity, [["model", "Model"], ["rmse", "RMSE", (x) => x.toFixed(3)]])}</section>
  <section class="card"><h2>Duplicate descriptions (MinHash)</h2>${table(M.duplicates.threshold_table, [["threshold", "Jaccard ≥"], ["pairs_same_rescuer", "Pairs, same rescuer"], ["pairs_cross_rescuer", "Pairs, different rescuers"], ["share_listings_flagged", "Listings flagged", (x) => `${(100 * x).toFixed(2)}%`]])}</section>
  <section class="card"><h2>Cost and funds per 1,000 active users</h2>
    ${table(M.cost_table, [["monthly active users", "Monthly users"], ["worker requests / month", "Worker requests"], ["free plan cost (USD)", "Free plan (USD)"], ["paid plan upper bound (USD)", "Paid plan upper bound (USD)"], ["paid cost per 1,000 users (USD)", "Per 1,000 users (USD)"]])}
    <p>Simulated net funds per 1,000 active users per month: <b>${rm(s.funds_p50_rm)}</b> (P10 ${rm(s.funds_p10_rm)}, P90 ${rm(s.funds_p90_rm)}).
      Behavioural inputs are documented synthetic assumptions, not measurements. Model download: about ${Math.round(s.model_kb_gz)} KB compressed.</p></section>`;
}

function renderAbout() {
  view.innerHTML = `
  <section class="hero"><h1>How Runway works</h1></section>
  <div class="grid">
    <section class="card"><h2>Who pays</h2><ul>
      <li><b>Donors</b> fund a specific pet's runway goal.</li>
      <li><b>Owners rehoming a pet</b> can pay what they want for Runway Pro; registered rescuers get it free.</li>
      <li><b>Sponsors</b> fund a match pool for listings that are vaccinated and dewormed.</li></ul>
      <h2>What is simulated</h2><ul><li>Checkout (sandbox receipts, no card data)</li><li>Sponsor pool balance</li><li>Claim approvals</li></ul></section>
    <section class="card"><h2>Safeguards</h2><ul>
      <li>Bot check (Cloudflare Turnstile) on campaign creation and checkout when the API is deployed.</li>
      <li>Per-network rate limits and a card-testing rule (many small payments to different campaigns).</li>
      <li>Copied descriptions from another creator are held for review (MinHash similarity).</li>
      <li>Funds are released only against receipts or care claims capped by elapsed days.</li></ul>
      <h2>Privacy</h2><p>The model runs in your browser. Network addresses are stored only as salted hashes for an hour, for rate limiting.</p>
      ${cfg.repoUrl ? `<p><a href="${esc(cfg.repoUrl)}">Source code (MIT)</a></p>` : ""}</section>
  </div>`;
}

function toast(msg, isError) {
  document.querySelectorAll(".toast").forEach((el) => el.remove());
  const t = document.createElement("div");
  t.className = `toast${isError ? " err" : ""}`;
  t.setAttribute("role", "status");
  t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 4200);
}

boot();
