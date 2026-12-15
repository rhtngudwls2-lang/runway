// Exercises the Worker with an in-memory KV and a stubbed Turnstile endpoint.
// Usage: node tests/worker.test.mjs
import assert from "node:assert/strict";
import { handle } from "../worker/src/index.js";

class MemoryKV {
  constructor() { this.m = new Map(); }
  async get(k, type) { const v = this.m.get(k); return v === undefined ? null : type === "json" ? JSON.parse(v) : v; }
  async put(k, v) { this.m.set(k, v); }
}

const realFetch = globalThis.fetch;
globalThis.fetch = async (url, init) => {
  if (String(url).includes("turnstile")) {
    const token = init.body.get("response");
    return new Response(JSON.stringify({ success: token === "ok" }));
  }
  return realFetch(url, init);
};

const env = { RUNWAY_KV: new MemoryKV(), TURNSTILE_SECRET: "test", SPONSOR_POOL_RM: "20", DUP_THRESHOLD: "0.8" };
let ipCounter = 1;
const call = async (method, path, body, ip) => {
  const req = new Request(`https://api.test${path}`, {
    method, headers: { "content-type": "application/json", "cf-connecting-ip": ip || `10.0.0.${ipCounter}` },
    body: body ? JSON.stringify(body) : undefined,
  });
  const res = await handle(req, env);
  return { status: res.status, body: await res.json() };
};

const description = "Milo is a gentle three month old kitten found near a market in Petaling Jaya. He is litter " +
  "trained, dewormed and loves sleeping on laps. Looking for an indoor home with patient people.";
const base = { creatorId: "rescuer-a", turnstileToken: "ok", description, goalRm: 400, oneOffRm: 60, dailyRm: 4,
  expectedDays: 35, fixesApplied: true, pet: { name: "Milo", species: "cat", ageMonths: 3 } };

let r = await call("GET", "/api/health");
assert.equal(r.status, 200);

r = await call("POST", "/api/campaigns", { ...base, turnstileToken: "bad" });
assert.equal(r.status, 403, "bot check must block");

r = await call("POST", "/api/campaigns", base);
assert.equal(r.status, 201);
const id = r.body.campaign.id;
assert.equal(r.body.campaign.status, "active");

r = await call("POST", "/api/campaigns", { ...base, creatorId: "rescuer-b", pet: { name: "Copy" } });
assert.equal(r.body.campaign.status, "held_for_review", "copied description from another creator is held");

r = await call("POST", "/api/campaigns", { ...base, pet: { name: "Milo 2" } });
assert.equal(r.body.campaign.status, "active", "same creator reusing a template is allowed");

r = await call("POST", "/api/checkout", { kind: "donation", campaignId: id, amountRm: 2, turnstileToken: "ok" });
assert.equal(r.status, 400, "below minimum");

r = await call("POST", "/api/checkout", { kind: "donation", campaignId: id, amountRm: 15, turnstileToken: "ok" });
assert.equal(r.status, 201);
assert.equal(r.body.receipt.sandbox, true);
assert.equal(r.body.receipt.matchRm, 15);
r = await call("POST", "/api/checkout", { kind: "donation", campaignId: id, amountRm: 15, turnstileToken: "ok" });
assert.equal(r.body.receipt.matchRm, 5, "sponsor pool caps the match");
assert.equal(r.body.campaign.raisedRm, 30);
assert.equal(r.body.campaign.fundedDays, (30 + 20 - 60) / 4 < 0 ? 0 : (30 + 20 - 60) / 4);

const ids = [];
for (let i = 0; i < 4; i++) {
  const c = await call("POST", "/api/campaigns", { ...base, creatorId: `r${i}`, description: `pet ${i}`, pet: { name: `P${i}` } }, `10.9.9.${i}`);
  ids.push(c.body.campaign.id);
}
const attacker = "10.66.66.66";
for (let i = 0; i < 3; i++) {
  r = await call("POST", "/api/checkout", { kind: "donation", campaignId: ids[i], amountRm: 5, turnstileToken: "ok" }, attacker);
  assert.equal(r.status, 201);
}
r = await call("POST", "/api/checkout", { kind: "donation", campaignId: ids[3], amountRm: 5, turnstileToken: "ok" }, attacker);
assert.equal(r.status, 429, "card-testing velocity rule");

r = await call("POST", `/api/campaigns/${id}/claims`, { creatorId: "someone-else", amountRm: 10, kind: "receipt" });
assert.equal(r.status, 403);
r = await call("POST", `/api/campaigns/${id}/claims`, { creatorId: "rescuer-a", amountRm: 45, kind: "receipt" });
assert.equal(r.status, 201);
r = await call("POST", `/api/campaigns/${id}/claims`, { creatorId: "rescuer-a", amountRm: 10, kind: "care" });
assert.equal(r.status, 400, "care claims cannot exceed elapsed days x daily cost");

r = await call("POST", "/api/checkout", { kind: "pro", amountRm: 6, turnstileToken: "ok" });
assert.equal(r.status, 201);

r = await call("GET", "/api/campaigns");
assert.ok(r.body.campaigns.every((c) => c.status === "active"));

console.log("WORKER TESTS OK");
