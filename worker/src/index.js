// Runway API: campaign storage, sandbox checkout, sponsor match and claim ledger.
// Bindings: RUNWAY_KV (KV namespace). Vars: ALLOWED_ORIGIN, SPONSOR_POOL_RM, DUP_THRESHOLD.
// Secret: TURNSTILE_SECRET (wrangler secret put TURNSTILE_SECRET).
import { minhash, similarity } from "../../web/lib/minhash.js";

const LIMITS = {
  donation: { min: 5, max: 1000 },
  pro: { min: 5, max: 100 },
  createPerHour: 5,
  checkoutPer10Min: 10,
  cardTestWindowMs: 10 * 60 * 1000,
  cardTestSmallRm: 10,
  cardTestDistinct: 4,
  indexCap: 5000,
};

const json = (body, status, cors) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json", ...cors } });

function corsHeaders(env, request) {
  const allowed = (env.ALLOWED_ORIGIN || "*").split(",").map((s) => s.trim());
  const origin = request.headers.get("origin") || "";
  const allow = allowed.includes("*") ? "*" : allowed.includes(origin) ? origin : allowed[0];
  return { "access-control-allow-origin": allow, "access-control-allow-methods": "GET,POST,OPTIONS",
    "access-control-allow-headers": "content-type", vary: "origin" };
}

async function sha256(text) {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function verifyTurnstile(env, token, ip) {
  if (!env.TURNSTILE_SECRET) return false;
  if (!token || typeof token !== "string") return false;
  const form = new FormData();
  form.append("secret", env.TURNSTILE_SECRET);
  form.append("response", token);
  if (ip) form.append("remoteip", ip);
  const r = await fetch("https://challenges.cloudflare.com/turnstile/v0/siteverify", { method: "POST", body: form });
  const out = await r.json();
  return out.success === true;
}

async function getJSON(env, key, fallback) {
  const v = await env.RUNWAY_KV.get(key, "json");
  return v ?? fallback;
}

const putJSON = (env, key, value, ttl) =>
  env.RUNWAY_KV.put(key, JSON.stringify(value), ttl ? { expirationTtl: ttl } : undefined);

function round2(x) {
  return Math.round(x * 100) / 100;
}

function publicCampaign(c) {
  const fundedDays = c.dailyRm > 0 ? Math.max(0, c.raisedRm + c.matchedRm - c.oneOffRm) / c.dailyRm : 0;
  return {
    id: c.id, status: c.status, createdAt: c.createdAt, pet: c.pet, goalRm: c.goalRm, oneOffRm: c.oneOffRm,
    dailyRm: c.dailyRm, expectedDays: c.expectedDays, raisedRm: round2(c.raisedRm), matchedRm: round2(c.matchedRm),
    claimedRm: round2(c.claimedRm), donations: c.donations, fundedDays: round2(fundedDays),
    matchEligible: c.matchEligible, recent: c.receipts.slice(-5).map((r) => ({ amountRm: r.amountRm, at: r.at })),
  };
}

async function ipRecord(env, ipHash) {
  return getJSON(env, `ip:${ipHash}`, { events: [] });
}

function recentEvents(rec, kind, windowMs, now) {
  return rec.events.filter((e) => e.kind === kind && now - e.at < windowMs);
}

export async function handle(request, env) {
  const cors = corsHeaders(env, request);
  if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: cors });
  const url = new URL(request.url);
  const path = url.pathname.replace(/\/+$/, "");
  const ip = request.headers.get("cf-connecting-ip") || "0.0.0.0";
  const ipHash = (await sha256(`${ip}|${env.IP_SALT || "runway"}`)).slice(0, 24);
  const now = Date.now();

  if (path === "/api/health") return json({ ok: true, sandbox: true }, 200, cors);

  if (path === "/api/sponsor" && request.method === "GET") {
    const pool = await getJSON(env, "sponsorpool", { remainingRm: Number(env.SPONSOR_POOL_RM || 500) });
    return json({ sandbox: true, remainingRm: round2(pool.remainingRm) }, 200, cors);
  }

  if (path === "/api/campaigns" && request.method === "GET") {
    const index = await getJSON(env, "index", []);
    const ids = index.filter((e) => e.status === "active").slice(-12).reverse().map((e) => e.id);
    const items = (await Promise.all(ids.map((id) => getJSON(env, `c:${id}`, null)))).filter(Boolean);
    return json({ campaigns: items.map(publicCampaign) }, 200, cors);
  }

  if (path === "/api/campaigns" && request.method === "POST") {
    const body = await request.json().catch(() => null);
    if (!body) return json({ error: "invalid json" }, 400, cors);
    const rec = await ipRecord(env, ipHash);
    if (recentEvents(rec, "create", 3600e3, now).length >= LIMITS.createPerHour)
      return json({ error: "Too many campaigns from this network in the last hour." }, 429, cors);
    if (!(await verifyTurnstile(env, body.turnstileToken, ip))) return json({ error: "Bot check failed." }, 403, cors);
    const pet = body.pet || {};
    const description = String(body.description || "").slice(0, 4000);
    const num = (v, lo, hi) => Math.min(hi, Math.max(lo, Number(v) || 0));
    const creatorId = String(body.creatorId || "").slice(0, 64);
    if (!creatorId || !pet.name) return json({ error: "creatorId and pet.name are required" }, 400, cors);
    const sig = minhash(description);
    const index = await getJSON(env, "index", []);
    const threshold = Number(env.DUP_THRESHOLD || 0.8);
    const dup = sig && index.find((e) => e.status === "active" && e.sig && e.creatorId !== creatorId &&
      similarity(sig, e.sig) >= threshold);
    const id = crypto.randomUUID().slice(0, 8);
    const campaign = {
      id, creatorId, createdAt: new Date(now).toISOString(), status: dup ? "held_for_review" : "active",
      heldReason: dup ? `description matches campaign ${dup.id} from another creator` : null,
      pet: { name: String(pet.name).slice(0, 40), species: pet.species === "dog" ? "dog" : "cat",
        ageMonths: num(pet.ageMonths, 0, 300), state: String(pet.state || "").slice(0, 40),
        likelyBand: String(pet.likelyBand || "").slice(0, 20), quantity: num(pet.quantity, 1, 20) },
      goalRm: round2(num(body.goalRm, 0, 20000)), oneOffRm: round2(num(body.oneOffRm, 0, 20000)),
      dailyRm: round2(num(body.dailyRm, 0, 500)), expectedDays: round2(num(body.expectedDays, 0, 365)),
      matchEligible: Boolean(body.fixesApplied), raisedRm: 0, matchedRm: 0, claimedRm: 0, donations: 0,
      receipts: [], claims: [],
    };
    index.push({ id, creatorId, sig, status: campaign.status });
    rec.events.push({ kind: "create", at: now });
    rec.events = rec.events.filter((e) => now - e.at < 3600e3);
    await Promise.all([
      putJSON(env, `c:${id}`, campaign),
      putJSON(env, "index", index.slice(-LIMITS.indexCap)),
      putJSON(env, `ip:${ipHash}`, rec, 3600),
    ]);
    return json({ campaign: publicCampaign(campaign), heldReason: campaign.heldReason }, 201, cors);
  }

  const m = path.match(/^\/api\/campaigns\/([\w-]{1,40})(\/claims)?$/);
  if (m && request.method === "GET" && !m[2]) {
    const c = await getJSON(env, `c:${m[1]}`, null);
    return c ? json({ campaign: publicCampaign(c) }, 200, cors) : json({ error: "not found" }, 404, cors);
  }

  if (m && m[2] && request.method === "POST") {
    const body = await request.json().catch(() => ({}));
    const c = await getJSON(env, `c:${m[1]}`, null);
    if (!c) return json({ error: "not found" }, 404, cors);
    if (body.creatorId !== c.creatorId) return json({ error: "Only the campaign creator can claim." }, 403, cors);
    const amount = round2(Number(body.amountRm) || 0);
    const available = c.raisedRm + c.matchedRm - c.claimedRm;
    const kind = body.kind === "care" ? "care" : "receipt";
    if (amount <= 0 || amount > available) return json({ error: `Claim must be between RM 0 and RM ${round2(available)}.` }, 400, cors);
    if (kind === "care") {
      const elapsedDays = Math.max(1, (now - Date.parse(c.createdAt)) / 86400e3);
      const careClaimed = c.claims.filter((x) => x.kind === "care").reduce((a, x) => a + x.amountRm, 0);
      if (careClaimed + amount > elapsedDays * c.dailyRm + 1e-9)
        return json({ error: "Care claims cannot run ahead of the days since the campaign started." }, 400, cors);
    }
    const claim = { id: crypto.randomUUID().slice(0, 8), kind, amountRm: amount, at: new Date(now).toISOString(),
      status: "approved_sandbox", note: String(body.note || "").slice(0, 200) };
    c.claims.push(claim);
    c.claimedRm += amount;
    await putJSON(env, `c:${c.id}`, c);
    return json({ claim, campaign: publicCampaign(c) }, 201, cors);
  }

  if (path === "/api/checkout" && request.method === "POST") {
    const body = await request.json().catch(() => null);
    if (!body) return json({ error: "invalid json" }, 400, cors);
    const kind = body.kind === "pro" ? "pro" : "donation";
    const amount = round2(Number(body.amountRm) || 0);
    const lim = LIMITS[kind];
    if (amount < lim.min || amount > lim.max)
      return json({ error: `Amount must be between RM ${lim.min} and RM ${lim.max}.` }, 400, cors);
    const rec = await ipRecord(env, ipHash);
    const pays = recentEvents(rec, "pay", LIMITS.cardTestWindowMs, now);
    if (pays.length >= LIMITS.checkoutPer10Min)
      return json({ error: "Too many payments from this network. Try again later." }, 429, cors);
    const smallDistinct = new Set(pays.filter((e) => e.amountRm <= LIMITS.cardTestSmallRm).map((e) => e.campaignId));
    if (amount <= LIMITS.cardTestSmallRm && body.campaignId) smallDistinct.add(body.campaignId);
    if (smallDistinct.size >= LIMITS.cardTestDistinct)
      return json({ error: "Payment blocked: pattern looks like card testing." }, 429, cors);
    if (!(await verifyTurnstile(env, body.turnstileToken, ip))) return json({ error: "Bot check failed." }, 403, cors);

    let c = null;
    let matchRm = 0;
    if (kind === "donation") {
      c = await getJSON(env, `c:${body.campaignId}`, null);
      if (!c) return json({ error: "campaign not found" }, 404, cors);
      if (c.status !== "active") return json({ error: "This campaign is under review." }, 409, cors);
    }
    const writes = [];
    if (c && c.matchEligible) {
      const pool = await getJSON(env, "sponsorpool", { remainingRm: Number(env.SPONSOR_POOL_RM || 500) });
      matchRm = round2(Math.min(amount, pool.remainingRm));
      if (matchRm > 0) {
        pool.remainingRm = round2(pool.remainingRm - matchRm);
        writes.push(putJSON(env, "sponsorpool", pool));
      }
    }
    const receipt = { id: `sbx_${crypto.randomUUID().replace(/-/g, "").slice(0, 12)}`, sandbox: true, kind, amountRm: amount,
      matchRm, campaignId: c ? c.id : null, at: new Date(now).toISOString() };
    if (c) {
      c.raisedRm += amount;
      c.matchedRm += matchRm;
      c.donations += 1;
      c.receipts.push({ id: receipt.id, amountRm: amount, matchRm, at: receipt.at });
      c.receipts = c.receipts.slice(-50);
      writes.push(putJSON(env, `c:${c.id}`, c));
    }
    rec.events.push({ kind: "pay", at: now, amountRm: amount, campaignId: body.campaignId || null });
    rec.events = rec.events.filter((e) => now - e.at < 3600e3);
    writes.push(putJSON(env, `ip:${ipHash}`, rec, 3600));
    await Promise.all(writes);
    return json({ receipt, campaign: c ? publicCampaign(c) : null }, 201, cors);
  }

  return json({ error: "not found" }, 404, cors);
}

export default { fetch: (request, env) => handle(request, env) };
