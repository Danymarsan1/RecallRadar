# RecallRadar

**Detecting latent car safety-defect clusters in raw NHTSA driver complaints *before* a recall or ODI investigation exists — discovery without a query.**

- **Live Interactive Dashboard:** https://recallradar-seven.vercel.app
- **Repository:** https://github.com/Danymarsan1/RecallRadar

Built for **Subquadratic's Contextmaxxing Competition** (`#BuiltWithSavant #contest`) using the full SubQ stack:
- **`subq-savant-1.4` (`POST /v1/chat/completions`)** — single-pass zero-query discovery over **0.92M–3.66M real tokens** of anonymized owner complaints (no keyword filtering, no RAG, no ODI component codes).
- **`subq-snap-1.3` (`POST /v1/systemone`)** — calibrated decision gates (`choice`, `score`, `noul`) testing each candidate cluster against random corpus controls with a sequential stopping rule (`CONFIRM_ALERT` / `WATCHLIST` / `REJECT_NOISE`).

---

## Why Long Context (and Why RAG Fails Here)

You cannot write a retrieval query for a vehicle defect you do not know exists. Owners describe the same physical failure with incompatible vocabulary (*"steering locked at a red light"*, *"wheel went heavy pulling out of driveway"*, *"EPS died after stop"*), buried inside tens of thousands of nuisance complaints (infotainment reboots, paint bubbling, wipers, rattles).

Putting an entire vehicle platform's complaint history into a single **SubQ Savant 1.4** context window lets the model reason simultaneously over global frequencies, model-year concentration, temporal spikes (`T-` months before freeze), mileage patterns, and crash/fire/injury flags.

---

## Blind Backtest Results (5 NHTSA Campaigns, 13.0M Real Tokens)

Every corpus is frozen **6 months before `min(recall_date, earliest_related_ODI_investigation_open)`**, brand/model/OEM aliases are scrubbed to `PLATFORM` (**10,732 leaks removed**), telltale words (`recall`, `NHTSA`, `ODI`, `TSB`, campaign numbers) are purged, and the official ODI component field (`COMPDESC`) is **stripped from Savant's input** and kept strictly for post-hoc scoring.

| Campaign | Platform (Vehicles) | Real Prompt Tokens | Freeze → Recall Lead | Savant 1.4 Discovery | Citations Valid & Pre-Freeze | Snap 1.3 Gate Verdict | TF-IDF Baseline |
|---|---|---:|---:|---|---:|---|---|
| **25V092000** | Tesla Model 3 / Y (376K) | 917,885 | **6.05 mo** | **HIT — Rank #1:** Electric power-steering assist loss (`100%` ODI `STEERING`, `54%` MY2023) | **13/13 (100%)** | `CONFIRM_ALERT` (`prec=0.84`, `noul=1.00`, `0.57s`) | Missed (0%) |
| **26V369000** | Ford Focus (258K) | 3,658,015 | **38.83 mo** *(6.05 mo pre-ODI)* | **HIT — Rank #2 (Promoted to #1 Alert by Snap):** Stuck-open canister purge valve + tank deformation (`100%` MY2012–2018) | **15/15 (100%)** | `CONFIRM_ALERT` (`prec=0.83`, `noul=1.00`, `0.98s`); rejected noisy #1 clutch cluster (`REJECT_NOISE`, `prec=0.39`) | Missed (0%) |
| **26V448000** | Ford Explorer (288K) | 3,530,225 | **47.57 mo** *(6.05 mo pre-ODI)* | **HIT — Rank #10 (Highest Snap Precision):** Exterior A-pillar/roof-rail trim detachment (`75%` MY2016–2019, `67%` ODI `STRUCTURE`) | **12/12 (100%)** | `CONFIRM_ALERT` (`prec=0.92`, `noul=1.00`, `0.33s`) | Missed (0%) |
| **25V741000** | Jeep Grand Cherokee / Wrangler 4xe (320K) | 3,154,470 | 6.01 mo | *Sub-trim dilution:* surfaced 10 real legacy ICE Jeep defects (shifter rollaway, oil cooler fire, alternator fire, TIPM stall) while niche PHEV 4xe battery signal was crowded out | **149/149 (100%)** | 10/10 `CONFIRM_ALERT` on real historical Jeep defects | Missed (0%) |
| **26V495000** | Ram 1500 (1.27M) | 1,758,909 | 5.95 mo | *Negative/FMVSS control:* factory-audit FMVSS 210 rear seat-belt anchor recall (~1.2% complaint share); Savant did **not** hallucinate it and surfaced 10 real complaint-driven Ram defects (EPS, ABS, eTorque, EGR cooler fire, CP4 pump) | **136/136 (100%)** | 9 `CONFIRM_ALERT`, 1 `WATCHLIST` | Missed (0%) |

### Key Aggregate Metrics
- **13,019,504 real input tokens** across 5 single-pass Savant 1.4 runs (`subq-savant-1.4`).
- **625 / 625 cited complaint IDs verified programmatically (100.0% valid, 100.0% pre-freeze, 0 hallucinated IDs)** across all 46 discovered safety clusters (`results/benchmark_summary.json`).
- **3 / 3 complaint-driven platform recalls detected blind** — **6.05 to 47.57 months before official recall** (and **6.05 months before ODI opened investigations** `RQ23006` and `PE23001`).
- **Snap 1.3 (`POST /v1/systemone`)** evaluated all 46 clusters against randomized corpus controls in **0.3s–1.9s per gate**, rejecting a noisy #1 cluster on `26V369000` (`REJECT_NOISE`) so the true CPV recall became the #1 confirmed alert.

---

## Context-Window Ablation (`25V092000` — Tesla Model 3/Y)

Same frozen blind corpus (`5,703` complaints, `917,885` tokens), same model (`subq-savant-1.4`), varying only context strategy:

| Method | True Recall Rank (`STEERING:EPS`) | ODI Component Match | Affected MY2023 Share | Est. Cluster Size | Runtime |
|---|---:|---:|---:|---:|---:|
| **Savant 1.4 (1-pass full context)** | **#1** | **100% (13/13)** | **54% (7/13)** | 400 | **11.0 min** |
| **Chunked 128K Map-Reduce** (4 chunks + reduce) | #3 | 93% (14/15) | 33% (5/15) | 174 | 15.2 min |
| **TF-IDF + MiniBatchKMeans** (zero-query) | Unranked (miss) | 0% | 0% | — | 0.1 min |

Chunking loses global cross-year prevalence, demotes the true steering defect behind noisier high-volume complaints (phantom braking, unintended acceleration), underestimates cluster size by >50%, and takes 38% longer.

---

## Interactive Web Dashboard

An interactive static dashboard (`web/index.html`) ships pre-loaded with all 5 Savant 1.4 + Snap 1.3 runs, baselines, freeze-date timelines, and clickable cited complaint IDs showing anonymized narratives alongside verified NHTSA `ODINO` numbers and filing dates.

```bash
# Serve locally (no API key required to explore pre-computed results)
python -m http.server 8080 --directory web
# Open http://localhost:8080
```

---

## Reproducing the Pipeline

```bash
# 1. Build blind NHTSA corpora (requires official NHTSA flat files in data/raw/)
python src/build_cases.py

# 2. Run SubQ Savant 1.4 single-pass discovery
SUBQ_API_KEY=... python src/run_case.py 25V092000 low

# 3. Verify all cited IDs, pre-freeze dates, and ODI ground truth
python src/score_case.py 25V092000
python src/score_case.py --all

# 4. Run SubQ Snap 1.3 random-control sequential gates (/v1/systemone)
SUBQ_API_KEY=... python src/snap_gates.py 25V092000

# 5. Run baselines (local TF-IDF or 128K-chunked LLM map-reduce)
python src/baseline_chunked.py 25V092000 --mode tfidf
SUBQ_API_KEY=... python src/baseline_chunked.py 25V092000 --mode chunked-llm --max-chunks 4

# 6. Export results to the static web dashboard
python src/export_web_data.py
```

Data source: public-domain NHTSA Office of Defects Investigation (ODI) flat files (`FLAT_CMPL`, `FLAT_RCL_POST_2010`, `FLAT_INV` from `static.nhtsa.gov/odi/ffdd/`).
