// Capture Media Gallery screenshots from a running deployment.
// Usage: npx -y -p playwright node tools/screenshots.mjs https://your-site.example/ [out_dir]
import { chromium } from "playwright";
import { mkdirSync } from "node:fs";

const base = (process.argv[2] || "http://localhost:8000/").replace(/#.*$/, "");
const out = process.argv[3] || "docs/media";
mkdirSync(out, { recursive: true });

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
await page.goto(`${base}#/plan`);
await page.waitForSelector(".bars");
await page.screenshot({ path: `${out}/1-plan.png`, fullPage: true });

await page.click("#create");
await page.waitForTimeout(2500);
await page.click("#dialog-ok");
await page.waitForSelector(".donate", { timeout: 15000 });
await page.screenshot({ path: `${out}/2-campaign.png`, fullPage: true });

await page.goto(`${base}#/model`);
await page.waitForSelector("table");
await page.screenshot({ path: `${out}/3-model-card.png`, fullPage: true });

const phone = await browser.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3 });
await phone.goto(`${base}#/plan`);
await phone.waitForSelector(".bars");
await phone.locator("#results").scrollIntoViewIfNeeded();
await phone.screenshot({ path: `${out}/4-mobile.png` });
await browser.close();
console.log(`saved to ${out}/`);
