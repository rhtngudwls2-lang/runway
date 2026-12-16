// Deployment settings. Leave apiBase empty to run fully in the browser sandbox (GitHub Pages only).
// turnstileSiteKey below is Cloudflare's public test key that always passes; replace it with your own site key
// when the Worker is deployed with a matching TURNSTILE_SECRET.
window.RUNWAY_CONFIG = {
  apiBase: "https://runway-api.rhtngudwls2.workers.dev",
  turnstileSiteKey: "1x00000000000000000000AA",
  sponsorPoolRm: 500,
  dupThreshold: 0.8,
  notebookUrl: "",
  repoUrl: "",
};
