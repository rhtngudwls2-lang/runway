# Runway: costed fundraising goals from predicted adoption wait

## The problem

While an animal waits for a home, its rescuer pays for food and vet care without knowing how long the wait will be. A generic "please donate" post gives donors no number to fund and the rescuer no idea which listing changes might shorten the wait. Paid AI tools charge per call, which a rescuer funding one cat at a time cannot justify.

## What Runway does

Runway is a listing add-on for PetFinder.my that also runs as a standalone website. A rescuer fills in the fields of a listing form, a model in the browser predicts the probability of each adoption-speed band, and Runway turns that distribution into:

1. **Expected wait as a range**: the most likely band plus the chance of waiting more than 100 days, never a single date.
2. **A runway goal**: expected days × daily care cost × number of animals, plus any vaccination, deworming or sterilisation still missing, using unit costs the rescuer can edit.
3. **Ranked listing fixes**: how the predicted wait changes if one field changes (more photos, a video, vaccinated, sterilised, fee waived), next to what the fix costs.
4. **A campaign page** showing progress as "days of care funded".

All of this runs on the visitor's device; the server only stores campaigns and sandbox payments.

## Who pays, and how money reaches rescuers

- **Donors** give to one animal's runway goal. In production the money lands in PetFinder.my's payment account and the rescuer draws it down with vet receipts or weekly care claims, capped at the days funded. If the animal is adopted early, the balance moves to a shelter pool, which donors accept at checkout.
- **Owners rehoming their own pet** can unlock **Runway Pro**, pay-what-you-want (suggested RM {{pro_price}}, minimum RM 5): the full ranked list of fixes, a description checklist and a printable poster with the campaign link. Registered rescuers get Pro free. Pro revenue goes to the shelter pool.
- **Sponsors** such as pet-food brands and vet clinics fund a matching pool that doubles donations to listings that applied a recommended fix, such as a completed vaccination.

**Simulated hooks.** Checkout (a Cloudflare Worker endpoint issuing sandbox receipts, never seeing card data), the sponsor match pool and the disbursement ledger are simulated. No real money moves and no API keys appear anywhere. Going live means putting a licensed payment provider behind the same endpoint.

## Data and model

The adoption starter data has {{n_listings}} labelled listings from {{n_rescuers}} rescuers; the Pawpularity data is used for a feature test. The model uses only what a rescuer types: the tabular listing fields, photo and video counts, and the description. The sentiment and image-API metadata are left out on purpose, because the app cannot call those paid APIs for a new listing.

The description becomes a TF-IDF plus ridge score ({{n_terms}} terms) that feeds a multiclass LightGBM model ({{n_trees}} trees) with the tabular fields. Both export to one JSON file (about {{model_kb}} KB compressed) evaluated by about 60 lines of JavaScript. A repository test checks 200 exported parity vectors: browser and Python probabilities must agree within 1e-6.

## Validation

The ten most active rescuers posted {{top10_share}} of all listings, often with templated text, so a random split would let the model recognise the rescuer rather than the animal. Headline numbers use 5-fold GroupKFold by RescuerID, with the text model refit inside each fold on inner grouped folds. {{share_100d}} of listings were not adopted after 100 days.

| Model (grouped 5-fold) | QWK | Log loss | MAE, days |
|---|---|---|---|
| Prior (band frequencies) | {{prior_qwk}} | {{prior_ll}} | {{prior_mae}} |
| Logistic regression, tabular | {{logit_qwk}} | {{logit_ll}} | {{logit_mae}} |
| LightGBM, tabular | {{tab_qwk}} | {{tab_ll}} | {{tab_mae}} |
| **LightGBM, tabular + text (deployed)** | **{{qwk}}** | **{{ll}}** | **{{mae}}** |

QWK scores the most likely band, which the app displays. MAE uses band midpoints, counting the 100+ day band as 120 days (an assumption). Log loss matters most because the budget uses the whole distribution.

- **Leakage check.** The same pipeline scored on a random split reaches QWK {{leak_qwk}} ({{leak_gap}}). {{leak_note}}
- **Rescuer ablation.** Adding each rescuer's listing count gives QWK {{abl_qwk}} ({{abl_gap}}). Only an integration inside PetFinder.my could supply it, so it stays out of the headline model.
- **Calibration.** For P(not adopted after 100 days), the probability behind the largest goals, the Brier score is {{brier}} and the expected calibration error is {{ece}}.

## Error analysis and limitations

- Individual predictions are coarse (QWK {{qwk}}), so the app shows a range and a budget band, not a promise.
- {{seg_note}}
- What-if effects are associations, not causal effects. The average change in predicted wait across eligible listings is {{photo_delta}} days for 0-2 photos raised to 5, {{video_delta}} days for adding a video and {{vacc_delta}} days for vaccination. The app phrases them as "listings like this one" and hides any fix that does not improve that listing's prediction.
- On Pawpularity, the 12 composition flags reach RMSE {{paw_best}} against {{paw_base}} for predicting the mean ({{paw_gain}}). {{paw_decision}}
- The data is from Malaysia in 2018-2019; patterns and prices may have drifted, so a pilot should retrain on recent outcomes. Default unit costs are assumptions until a rescuer edits them.

## Safeguards against bots and abuse

- **Bot checks and rate limits.** Campaign creation and checkout require a Cloudflare Turnstile token, and the Worker rate-limits each IP address.
- **Card testing.** A velocity rule blocks many small payments across different campaigns within minutes.
- **Copied campaigns.** The Worker computes a 64-value MinHash of each description and holds cross-rescuer near-copies (Jaccard ≥ 0.8) for review. {{dup_note}}
- **Disbursement controls.** Money is released only against receipts or claims, capped by funded days, and payment amounts are bounded.

## Cost per 1,000 active users against funds raised

- **Inference.** There is no server inference. Each visitor downloads the {{model_kb}} KB model once and the browser caches it.
- **Hosting.** The site is static (GitHub Pages or Cloudflare Pages). The Worker handles about {{calls}} requests per 1,000 active users per month, which the free plan covers, so the monthly cost is USD 0.
- **Paid plan, upper bound.** Ignoring included quotas, the Workers Paid plan costs USD {{cost_1k}} per 1,000 users at 1,000 monthly users, almost all of it the USD 5 minimum, and USD {{cost_100k}} per 1,000 users at 100,000 monthly users.

Funds come from a Monte Carlo simulation in the Notebook. Its behavioural inputs are documented synthetic assumptions, not measurements:

- donor conversion {{don_mid}}% (range {{don_lo}}-{{don_hi}}%),
- average gift RM {{gift_mid}} (range RM {{gift_lo}}-{{gift_hi}}),
- {{pro_conv}}% of rehoming owners buying Pro,
- a 2-4% payment fee and RM {{fx}} to the US dollar.

The median net result is **RM {{f50}} per 1,000 active users per month** (P10 RM {{f10}}, P90 RM {{f90}}), about USD {{f50_usd}}. At 100,000 monthly users, median funds are about {{ratio_100k}} times the paid-plan cost. Pro contributes {{pro_share}} of funds, so donations carry the system and Pro mainly helps owners write better listings. Across the starter listings, the median runway goal is RM {{goal_med}} for a median expected wait of {{days_med}} days.

## Award categories and reproducibility

Runway targets **Budget Deployment** (classical model, browser inference, static hosting, free-tier Worker) and **Premium Feature** (Runway Pro). The Notebook runs end to end on a Kaggle CPU and writes the browser model, parity vectors, `metrics.json` and every number in this Writeup; the live demo loads those exact files and shows the same metrics on its "Model card" tab. The code is MIT-licensed.
