# Runway

Runway turns a pet listing into a costed fundraising goal. A LightGBM model trained on the PetFinder.my adoption
starter data predicts how long the animal is likely to wait. The app converts that prediction into days of care plus
missing vet procedures, and it ranks the listing fixes associated with shorter waits. Donors fund a specific
animal's runway, and progress is shown as days of care funded.

Built for the Kaggle research hackathon *PetFinder.my - AI Fur Good*. All payments are simulated.

## How it fits together

```
Kaggle notebook ──► web/model/runway_model.json   (trees + text model, evaluated in the browser)
                ├─► web/model/metrics.json        (validation, costs, simulation; shown on the Model card tab)
                └─► web/model/parity.json         (test vectors: browser output must equal Python output)

web/ (static, GitHub Pages or Cloudflare Pages)
  ├─ lib/runway-model.js   feature engineering, TF-IDF score, tree walk, budget, what-ifs
  ├─ lib/minhash.js        duplicate-description signature shared with the Worker
  └─ lib/api.js            talks to the Worker, or falls back to a sandbox stored in the browser

worker/ (Cloudflare Worker + KV)
  campaigns, sandbox checkout, sponsor match pool, claim ledger,
  Turnstile bot check, per-network rate limits, card-testing rule, copied-campaign hold
```

No paid API runs at request time. Inference costs nothing on the server.

## Repository layout

| Path | Contents |
|---|---|
| `notebook/runway_petfinder.ipynb` | End-to-end analysis, validation, export and Writeup numbers |
| `notebook/runway_notebook.py` | Source of the notebook (percent format); `tools/build_notebook.py` builds the `.ipynb` |
| `docs/writeup_template.md` | Writeup text; the notebook fills in every number and writes `WRITEUP.md` |
| `web/` | Static app |
| `worker/` | Cloudflare Worker |
| `tests/` | Synthetic fixture generator, browser/notebook parity test, Worker tests |

## Reproduce the model

1. On Kaggle, create a notebook from `notebook/runway_petfinder.ipynb` and attach the competition data. The
   notebook finds the adoption and Pawpularity CSV files anywhere under `/kaggle/input`.
2. Run all cells on CPU. The run writes these files to `/kaggle/working`:
   - `web_model/runway_model.json`, `web_model/metrics.json` and `web_model/parity.json`
   - `WRITEUP.md`
   - `figures/`
3. Download the three `web_model` files into `web/model/`. Then check them:

   ```bash
   node tests/parity.test.mjs        # must print PARITY OK
   ```

The notebook never contacts PetFinder.my. It exports no listing text, only model parameters, label names and
aggregate metrics.

## Run locally

```bash
cd web && python3 -m http.server 8000     # open http://localhost:8000
```

With `apiBase` empty in `web/config.js`, campaigns and sandbox payments are stored in the browser. That is enough for
a static demo.

## Deploy

**Static site (GitHub Pages).** Push to `main`. `.github/workflows/pages.yml` publishes `web/`. In the repository
settings, set Pages → Source to "GitHub Actions".

**API (Cloudflare Worker, free plan).**

```bash
cd worker
npm install
npx wrangler login
npx wrangler kv namespace create RUNWAY_KV      # paste the id into wrangler.toml
npx wrangler secret put TURNSTILE_SECRET        # your Turnstile secret key
npx wrangler deploy
```

Then update `web/config.js`:

- set `apiBase` to the Worker URL;
- set `turnstileSiteKey` to the matching Turnstile site key;
- restrict `ALLOWED_ORIGIN` in `wrangler.toml` to your site's origin.

For a dry run, Cloudflare's documented test keys work: site key `1x00000000000000000000AA` with secret
`1x0000000000000000000000000000000AA` always pass. Keys never go into the repository.

## Tests

```bash
python3 tests/make_fixture.py /tmp/fixture 3000       # synthetic data with the starter-data columns
mkdir -p out && RUNWAY_DATA_ROOT=/tmp/fixture RUNWAY_OUT=out python3 tools/run_notebook.py
node tests/parity.test.mjs out/web_model
node tests/worker.test.mjs
```

The fixture only proves that the code runs. Its values are random, and none of its numbers are reported anywhere.

## Money flow and safeguards

- **Donations** are held by the platform and released against vet receipts, or against care claims capped at
  elapsed days × daily cost. If the animal is adopted before the money is used, the balance goes to the shelter pool;
  the donor accepts this at checkout.
- **Runway Pro** (pay-what-you-want from RM 5) is for owners rehoming their own pet. Registered rescuers get it free.
- **Sponsor match**: a pool matches donations to listings that are vaccinated and dewormed.
- **Abuse controls**:
  - Turnstile on campaign creation and checkout.
  - Per-network rate limits, using salted IP hashes kept for one hour.
  - A card-testing rule: four or more small payments to different campaigns within ten minutes are blocked.
  - Copied descriptions (MinHash Jaccard ≥ 0.8 against another creator's active campaign) are held for review.

## Limitations

- The training data is from Malaysia in 2018-2019. A pilot should retrain on recent outcomes.
- What-if effects are associations, not causal effects.
- Default unit costs are rough assumptions until a rescuer edits them.
- The fundraising simulation uses documented synthetic behaviour assumptions.
- Workers KV is eventually consistent. Rate limits are therefore approximate, and a production deployment should move
  counters to Durable Objects.

## License

MIT. See `LICENSE`. The PetFinder.my starter data is not redistributed here.
