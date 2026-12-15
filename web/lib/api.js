// Runway API client. Uses the Cloudflare Worker when config.apiBase is set and reachable;
// otherwise falls back to a sandbox stored in this browser so the demo works on any static host.
import { minhash, similarity } from "./minhash.js";

const LS = "runway.sandbox.v1";

function loadStore() {
  try { return JSON.parse(localStorage.getItem(LS)) || null; } catch { return null; }
}

function saveStore(s) { localStorage.setItem(LS, JSON.stringify(s)); }

const round2 = (x) => Math.round(x * 100) / 100;

function publicCampaign(c) {
  const fundedDays = c.dailyRm > 0 ? Math.max(0, c.raisedRm + c.matchedRm - c.oneOffRm) / c.dailyRm : 0;
  const { creatorId, sig, receipts, claims, ...rest } = c;
  return { ...rest, fundedDays: round2(fundedDays), recent: receipts.slice(-5) };
}

class LocalSandbox {
  constructor(sponsorPoolRm, dupThreshold) {
    this.mode = "local";
    this.dupThreshold = dupThreshold;
    this.s = loadStore() || { campaigns: {}, order: [], sponsorRm: sponsorPoolRm, pays: [] };
  }
  persist() { saveStore(this.s); }
  async sponsor() { return { sandbox: true, remainingRm: round2(this.s.sponsorRm) }; }
  async listCampaigns() {
    return { campaigns: this.s.order.slice(-12).reverse().map((id) => this.s.campaigns[id])
      .filter((c) => c && c.status === "active").map(publicCampaign) };
  }
  async getCampaign(id) {
    const c = this.s.campaigns[id];
    if (!c) throw new Error("Campaign not found");
    return { campaign: publicCampaign(c) };
  }
  async createCampaign(body) {
    const sig = minhash(body.description || "");
    const dup = sig && Object.values(this.s.campaigns).find((c) => c.status === "active" && c.sig &&
      c.creatorId !== body.creatorId && similarity(sig, c.sig) >= this.dupThreshold);
    const id = Math.random().toString(36).slice(2, 10);
    const c = { id, creatorId: body.creatorId, sig, createdAt: new Date().toISOString(),
      status: dup ? "held_for_review" : "active", pet: body.pet, goalRm: round2(body.goalRm),
      oneOffRm: round2(body.oneOffRm), dailyRm: round2(body.dailyRm), expectedDays: round2(body.expectedDays),
      matchEligible: Boolean(body.fixesApplied), raisedRm: 0, matchedRm: 0, claimedRm: 0, donations: 0,
      receipts: [], claims: [] };
    this.s.campaigns[id] = c;
    this.s.order.push(id);
    this.persist();
    return { campaign: publicCampaign(c), heldReason: dup ? "description matches a campaign from another creator" : null };
  }
  async checkout(body) {
    const lim = body.kind === "pro" ? [5, 100] : [5, 1000];
    const amount = round2(Number(body.amountRm) || 0);
    if (amount < lim[0] || amount > lim[1]) throw new Error(`Amount must be between RM ${lim[0]} and RM ${lim[1]}.`);
    const now = Date.now();
    this.s.pays = this.s.pays.filter((p) => now - p.at < 600e3);
    const small = new Set(this.s.pays.filter((p) => p.amountRm <= 10).map((p) => p.campaignId));
    if (amount <= 10 && body.campaignId) small.add(body.campaignId);
    if (small.size >= 4) throw new Error("Payment blocked: pattern looks like card testing.");
    let c = null;
    let matchRm = 0;
    if (body.kind !== "pro") {
      c = this.s.campaigns[body.campaignId];
      if (!c) throw new Error("Campaign not found");
      if (c.status !== "active") throw new Error("This campaign is under review.");
      if (c.matchEligible) {
        matchRm = round2(Math.min(amount, this.s.sponsorRm));
        this.s.sponsorRm = round2(this.s.sponsorRm - matchRm);
      }
      c.raisedRm += amount;
      c.matchedRm += matchRm;
      c.donations += 1;
    }
    const receipt = { id: `sbx_${Math.random().toString(36).slice(2, 14)}`, sandbox: true, kind: body.kind,
      amountRm: amount, matchRm, campaignId: c ? c.id : null, at: new Date().toISOString() };
    if (c) c.receipts.push({ id: receipt.id, amountRm: amount, matchRm, at: receipt.at });
    this.s.pays.push({ at: now, amountRm: amount, campaignId: body.campaignId || null });
    this.persist();
    return { receipt, campaign: c ? publicCampaign(c) : null };
  }
  async claim(id, body) {
    const c = this.s.campaigns[id];
    if (!c) throw new Error("Campaign not found");
    if (body.creatorId !== c.creatorId) throw new Error("Only the campaign creator can claim.");
    const amount = round2(Number(body.amountRm) || 0);
    const available = c.raisedRm + c.matchedRm - c.claimedRm;
    if (amount <= 0 || amount > available) throw new Error(`Claim must be between RM 0 and RM ${round2(available)}.`);
    if (body.kind === "care") {
      const days = Math.max(1, (Date.now() - Date.parse(c.createdAt)) / 86400e3);
      const careClaimed = c.claims.filter((x) => x.kind === "care").reduce((a, x) => a + x.amountRm, 0);
      if (careClaimed + amount > days * c.dailyRm + 1e-9)
        throw new Error("Care claims cannot run ahead of the days since the campaign started.");
    }
    const claim = { id: Math.random().toString(36).slice(2, 10), kind: body.kind, amountRm: amount,
      at: new Date().toISOString(), status: "approved_sandbox" };
    c.claims.push(claim);
    c.claimedRm += amount;
    this.persist();
    return { claim, campaign: publicCampaign(c) };
  }
  isCreator(id, creatorId) { return this.s.campaigns[id]?.creatorId === creatorId; }
}

class RemoteApi {
  constructor(base) { this.mode = "remote"; this.base = base.replace(/\/+$/, ""); }
  async req(method, path, body) {
    const r = await fetch(this.base + path, { method, headers: { "content-type": "application/json" },
      body: body ? JSON.stringify(body) : undefined });
    const out = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(out.error || `Request failed (${r.status})`);
    return out;
  }
  sponsor() { return this.req("GET", "/api/sponsor"); }
  listCampaigns() { return this.req("GET", "/api/campaigns"); }
  getCampaign(id) { return this.req("GET", `/api/campaigns/${encodeURIComponent(id)}`); }
  createCampaign(body) { return this.req("POST", "/api/campaigns", body); }
  checkout(body) { return this.req("POST", "/api/checkout", body); }
  claim(id, body) { return this.req("POST", `/api/campaigns/${encodeURIComponent(id)}/claims`, body); }
  isCreator(id, creatorId) {
    const mine = JSON.parse(localStorage.getItem("runway.mine") || "[]");
    return mine.includes(id) && Boolean(creatorId);
  }
}

export async function connectApi(config) {
  if (config.apiBase) {
    try {
      const r = await fetch(config.apiBase.replace(/\/+$/, "") + "/api/health", { signal: AbortSignal.timeout(4000) });
      if (r.ok) return new RemoteApi(config.apiBase);
    } catch { /* fall back to the in-browser sandbox */ }
  }
  return new LocalSandbox(config.sponsorPoolRm, config.dupThreshold);
}
