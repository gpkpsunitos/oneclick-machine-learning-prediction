---
title: Gapura OneClick ML Service
emoji: ✈️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Gapura OneClick — ML Inference Service

FastAPI-based predictive analytics backend for the Gapura OneClick irregularity
reporting system (aviation ground handling). Production-hardened: self-healing
data layer, honest calibrated metrics, auth, and graceful degradation.

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness + last retrain metrics (never fetches the sheet; no auth) |
| GET | `/ready` | Readiness — all models trained & loadable (no auth) |
| GET | `/schema` | Current detected column mapping |
| POST | `/schema` | Override column mapping from the frontend |
| POST | `/forecast` | Daily report volume forecast (next N days, 1–90) |
| POST | `/seasonality` | STL trend/seasonal decomposition |
| POST | `/classify/category` | Classify report category from description text |
| POST | `/classify/subcategory` | Classify incident subcategory |
| POST | `/classify/root-cause` | Detect root cause |
| POST | `/analytics/trends` | Rising/falling trend detection per dimension |
| POST | `/analytics/forecast/by-dimension` | Per-entity weekly volume forecast |
| POST | `/risk-score` | Weighted risk ranking by airline, branch, area |
| POST | `/analyze` | All-in-one: classify + forecast for a single report |
| POST | `/retrain` | Trigger retrain — **runs in background, returns 202; poll `/health`**. Pass `{"wait": true}` to block |

### Classify request shape

```json
{
  "text": "Terjadi benturan antara GSE dan fuselage saat parking",
  "airline": "Garuda Indonesia",   // optional — all context fields improve accuracy
  "branch": "CGK",
  "area": "Apron Area",
  "category": "Occurrence",        // ignored by /classify/category (it's the target)
  "report_type": "NON CARGO"       // form/tab type: "CGO" | "NON CARGO"
}
```

Responses always include `label`, calibrated `confidence`, `status`
(`ok` ≥0.60 / `medium_confidence` / `low_confidence`), and ranked
`top_candidates`. Below 0.35 confidence the label is `UNCERTAIN` — the service
abstains instead of guessing.

## Configuration (env vars / HF Spaces Secrets)

| Variable | Description |
|----------|-------------|
| `GOOGLE_CREDENTIALS_JSON` | Full service account JSON as a single-line string |
| `GOOGLE_SHEET_ID` | Google Spreadsheet ID |
| `GOOGLE_SHEET_NAMES` | Comma-separated tab names (default: all tabs) |
| `RETRAIN_INTERVAL_HOURS` | Retrain frequency in hours (default: 6) |
| `APP_TZ` | Operational timezone for "today" anchoring (default: `Asia/Jakarta`) |
| `API_KEY` | If set, all endpoints except `/health`, `/ready`, `/docs` require `X-API-Key` header |
| `EMBEDDINGS_ENABLED` | `0` disables the sentence-embedding members (default: on) |
| `EMBEDDING_MODEL` | Sentence-transformers model id (default: multilingual mpnet-base-v2) |
| `CORS_ORIGINS` | Comma-separated allowed origins (default: `*`) |
| `DATA_CACHE_TTL_MINUTES` | Sheet snapshot TTL between re-fetches (default: 15) |
| `LOG_LEVEL` | Logging level (default: `INFO`) |

## Self-healing data layer

The sheet is hand-typed operational data — the service repairs it on every
fetch/retrain so sheet owners never need to clean up:

- **Test rows** (`Airlines`/`Station`/`Area`/`Report` = TEST/dummy) are dropped.
- **Future- or ancient-dated rows** are dropped, and every time window
  (forecast horizon, trend window, recency cutoff) is anchored to *today* in
  `APP_TZ` — one bad date can never shift analytics into a period that never
  happened.
- **Entity spellings** are canonicalized algorithmically (fuzzy clustering,
  most-frequent spelling wins): `IndiGO→IndiGo`, `Hongkong→Hong Kong Airlines`,
  and any *future* typo — no code change needed.
- **Label variants** are consolidated the same way (case, typos like
  `Profilling`, `(Apron)` suffixes), and tail classes too small to train on are
  rescued into their token-superset parents instead of being discarded.
- **Sheet outage ≠ service outage**: every successful fetch is snapshotted; if
  Google Sheets is unreachable, the last good snapshot serves requests.

Guards live in `test_cleaning.py` and `test_leakage.py` — run both before deploying.

## Schema Flexibility

Column roles (date, description, subcategory, root_cause, airline, branch,
area, status) are auto-detected on every retrain, with fuzzy recovery when
columns are renamed. To override immediately, `POST /schema`:

```json
{"mapping": {"date": "tanggal", "description": "uraian_kejadian", "subcategory": "sub_kategori"}}
```

## Analytics Models

| Model | Algorithm | Notes |
|-------|-----------|-------|
| Forecasting | Holt-Winters ExponentialSmoothing | Metrics from an honest 8-fold rolling backtest (weekly WAPE ≈26%). Returns an 80% band (±1.28·backtest-RMSE). Daily counts avg ~2/day — present **weekly** totals, not daily points |
| Category classification | tri-vote: TF-IDF (calibrated LR+SVC+CNB) + embedding-LR + embedding-kNN, per-role blend weights learned on OOF | ~68% CV / **71%** within high-confidence predictions (82% coverage). Label column never fed back as a feature |
| Subcategory classification | same tri-vote | ~57% CV / **83%** at high confidence (44% coverage) |
| Root cause classification | same tri-vote | ~44% CV / **84%** at high confidence over 14 classes. `Root Caused` is the label source → excluded from features |
| Embeddings | `paraphrase-multilingual-mpnet-base-v2`, CPU (~30ms/text) | Baked into the Docker image. Confidence is **Platt-recalibrated** on out-of-fold predictions — 0.8 means ≈80% correct. **OOD guard**: inputs whose nearest training neighbour is below the data-driven similarity floor return UNCERTAIN instead of a hallucinated label. Disable with `EMBEDDINGS_ENABLED=0` (graceful TF-IDF-only fallback) |
| Seasonality | STL (statsmodels) | period=7, robust=True. Weekday seasonality in the live data is weak/flat |
| Risk scoring | Weighted formula R = Σ(wᵢ·Cᵢ) | Deterministic. Open/recency rates Bayesian-shrunk so 1-incident entities can't top rankings; recency anchored to today |

> **Accuracy honesty:** numbers are 5-fold CV measured on **serve-shape input**
> (report text + optional context tokens), duplicate template texts collapsed
> so they can't leak across folds, test/future rows removed. They are lower
> than naively-measured numbers but reflect what the API actually delivers,
> and they rise as the sheet grows. Post-investigation columns (`Root Caused`,
> `Action Taken`) are used as *training augmentation only* — never as serve
> features. Send the optional context fields with classify requests; they
> measurably raise accuracy.

## Local development

```bash
./run_local.sh                      # venv + deps + .env + uvicorn on :7860
./run_local.sh --csv sample.csv     # pre-train from CSV before serving
python test_cleaning.py && python test_leakage.py   # data-hygiene guards
```
