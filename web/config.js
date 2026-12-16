// Deployment settings. Leave apiBase empty to run fully in the browser sandbox (GitHub Pages only).
// turnstileSiteKey is the public site key of this site's Turnstile widget; the Worker holds the matching
// TURNSTILE_SECRET. For a local dry run, Cloudflare's test site key 1x00000000000000000000AA always passes.
window.RUNWAY_CONFIG = {
  apiBase: "https://runway-api.rhtngudwls2.workers.dev",
  turnstileSiteKey: "0x4AAAAAAGyPbv5IMBhcqTwU",
  sponsorPoolRm: 500,
  dupThreshold: 0.8,
  notebookUrl: "https://www.kaggle.com/code/hyungjinjeon93/notebooke3472c9ec3",
  repoUrl: "https://github.com/rhtngudwls2-lang/runway",
};
