# RecallRadar

**Blind discovery of latent vehicle safety-defect clusters in raw NHTSA driver complaints 6 months before official NHTSA action — zero queries, zero RAG, verified with blind per-complaint Snap 1.3 gates.**

- **Live Interactive Dashboard:** https://recallradar-seven.vercel.app
- **Repository:** https://github.com/Danymarsan1/RecallRadar
- **License:** [MIT](LICENSE)

![RecallRadar interactive dashboard — Tesla Model 3/Y 25V092000 blind hit #1](docs/images/demo-tesla.png)

**Official NHTSA verification (`C04049` → `ODI 11535684`, filed August 1, 2023 — 12.5 months before our blind freeze and 18.5 months before recall `25V092000`):**

![Official NHTSA complaint ODI 11535684 for 2023 Tesla Model Y steering lock-up filed August 1, 2023](docs/images/nhtsa-odi-11535684.png)

Built for **Subquadratic's Contextmaxxing Competition** (`#BuiltWithSavant #contest`) using both SubQ models:
- **`subq-savant-1.4` (`POST /v1/chat/completions`)** — single-pass zero-query discovery over **0.92M–3.66M real tokens** of anonymized NHTSA owner complaints (no keyword filtering, no RAG, no ODI component coding).
- **`subq-snap-1.3` (`POST /v1/systemone`)** — blind per-complaint `noul` verification over shuffled cited complaints + random corpus controls (unlabeled `ITEM_01..ITEM_N`), computing programmatic `cited_match_rate`, `control_fp_rate`, and `net_lift` with a sequential stopping rule (`CONFIRM_ALERT` / `WATCHLIST` / `REJECT_NOISE`).

---

## 2-Minute Judge Path (Zero API Key Required)

1. **Explore the live results:** Open https://recallradar-seven.vercel.app (all 5 historical Savant 1.4 backtests + the **Live Dec 2026 Prospective Watchlist (`LIVE2026` — Hyundai Palisade)**, blind Snap 1.3 gates, TF-IDF & 128K-chunked baselines, and clickable `C00xxx` complaints with verified `ODINO` IDs and direct links to `nhtsa.gov`).
2. **Verify all committed outputs & offline tests locally:**
   ```bash
   git clone https://github.com/Danymarsan1/RecallRadar.git
   cd RecallRadar
   python -m unittest discover -s tests -v
   python -m http.server 8080 --directory web
   ```
   *(All committed Savant responses, scores, blind Snap 1.3 gate JSONs, and baseline scores live under `results/`.)*

---

## Architecture

![RecallRadar four-stage blind discovery and verification architecture](docs/images/architecture.svg)

---

## Blind Backtest Results (3/5 Top-10, 2/5 Top-3, 13.0M Real Tokens)

![RecallRadar blind backtest benchmark and context-window ablation chart](docs/images/benchmark-chart.png)

### Explicit Hit Criterion & Anti-Leakage Protocol
- **Hit criterion:** A campaign is counted as a **hit** only if Savant's output contains a cluster whose `mechanism_hypothesis` matches the official NHTSA recall's physical failure mechanism (scored strictly against the post-freeze `ground_truth.json`).
- **Freeze date:** Every corpus is frozen **6.0 months before `min(recall_date, earliest_related_ODI_investigation_open)`**. This measures **6.0 months of lead time before first official NHTSA action** (total time from freeze to recall is shown separately in parentheses, as ODI investigations can take 3+ years to mature into recalls).
- **Anti-leakage:** Brand, model, parent OEM aliases (`Ford`, `Chrysler`, `FCA`, `Stellantis`, `Jeep`, `Wrangler`, `4xe`, `Tesla`, `Model 3/Y`, etc.), telltale words (`recall`, `NHTSA`, `ODI`, `TSB`, campaign numbers), and the ODI component field (`COMPDESC`) are stripped from Savant's input. `COMPDESC` is retained only in `idmap.json` for post-hoc scoring.

| Campaign | Platform (Units) | Real Prompt Tokens | List Rate Cost *(Free Now)* | Freeze → First NHTSA Action *(→ Recall)* | Hit? & Savant 1.4 Rank | Pre-Freeze IDs Existing | Blind Snap 1.3 Gate (`cited` vs `ctrl FP`, `lift`) | TF-IDF Baseline |
|---|---|---:|---:|---:|---|---:|---|---|
| **25V092000** | Tesla Model 3 / Y (376K) | 917,885 | **$0.11** | **6.05 mo** *(no prior ODI inv)* | **HIT — #1/10:** EPS steering assist loss (`13/13` ODI `STEERING`, `7/13` MY2023) | 13/13 (100%) | `CONFIRM_ALERT` — `13/13 (100%)` vs `8%` ctrl FP, **`lift +0.92`**, `0.94s` | Miss (0/12) |
| **26V369000** | Ford Focus (258K) | 3,658,015 | **$0.40** | **6.05 mo pre-ODI** *(38.83 mo)* | **HIT — #2/6** *(promoted to #1 confirmed alert by Snap)*: Stuck-open CPV + fuel-tank deformation (`15/15` MY2012–2018) | 15/15 (100%) | `CONFIRM_ALERT` — `13/15 (87%)` vs `0/15 (0%)` ctrl FP, **`lift +0.87`**, `0.53s`; rejected noisy #1 clutch cluster (`REJECT_NOISE`, `1/15` vs `6/15`, `lift -0.33`) | Miss (0/12) |
| **26V448000** | Ford Explorer (288K) | 3,530,225 | **$0.37** | **6.05 mo pre-ODI** *(47.57 mo)* | **HIT — #10/10:** Exterior A-pillar/roof-rail trim detachment (`9/12` MY2016–2019, `8/12` ODI `STRUCTURE`) | 12/12 (100%) | `CONFIRM_ALERT` — `12/12 (100%)` vs `0/12 (0%)` ctrl FP, **`lift +1.00`**, `0.39s` | Miss (0/12) |
| **25V741000** | Jeep GC / Wrangler 4xe (320K) | 3,154,470 | **$0.05** *(cached; $0.33 uncached)* | 6.01 mo *(no prior ODI inv)* | **MISS (0/10):** Niche PHEV 4xe battery fires crowded out by 10 high-volume legacy ICE Jeep defects (shifter rollaway, oil-cooler fire, alternator fire, TIPM stall) | 149/149 (100%) | 10/10 `CONFIRM_ALERT` on legacy ICE defects (`93%–100%` cited vs `0%–13%` ctrl FP) | Miss (0/12) |
| **26V495000** | Ram 1500 (1.27M) | 1,758,909 | **$0.20** | 5.95 mo *(no prior ODI inv)* | **MISS (0/10):** Factory-audit FMVSS 210 rear seat-belt anchor defect (~1.2% complaint share); Savant did not hallucinate it and surfaced 10 complaint-led Ram defects (EPS, ABS, eTorque, EGR fire, CP4 pump) | 136/136 (100%) | `8 CONFIRM_ALERT`, `2 WATCHLIST` | Miss (0/12) |

### Summary Metrics
- **Hit rate:** **3 / 5** in Top-10 (**2 / 5** in Top-3: Tesla `#1`, Focus `#2`; Explorer `#10`). Note that **Tesla `25V092000` had no prior ODI investigation** (`earliest_related_investigation_open: null` — voluntary manufacturer recall), so the 6.05-month lead is directly before the recall itself.
- **API cost at published SubQ list rates across all 5 backtests (`13.0M` input + `195K` output + `46` blind Snap gates):** **$1.13 at list rates** (**$1.42 uncached**; **`$0.00` actual spend during SubQ's current free access window**) using official published token rates (`subq-savant-1.4`: `$0.10/1M` input, `$0.01/1M` cached, `$0.50/1M` output; `subq-snap-1.3`: `$0.04/1M` text input, `$0.00` output). Detecting the 376K-vehicle Tesla steering recall equates to **$0.11** at standard list rates (**`$0`** today on SubQ's `$0` Start tier, which provides `5M ITPM` on Savant and `1.2K RPM / 6M ITPM` on Snap).
- **Citation existence & temporal integrity:** **625 / 625** cited IDs exist in the frozen corpus and predate the freeze date (**0 hallucinated IDs**). Note: ID existence alone does not prove semantic support — semantic support is measured independently by Snap 1.3 below.
- **Blind per-complaint Snap 1.3 verification (46 clusters in 25s total, `0.34s–0.94s/gate`):**
  - Verdicts: **36 `CONFIRM_ALERT`**, **8 `WATCHLIST`**, **2 `REJECT_NOISE`**.
  - On `26V369000` (Ford Focus), Snap exposed that Savant's `#1` dual-clutch cluster had only `1/15 (7%)` blind semantic match vs `6/15 (40%)` control FP (`lift -0.33` → `REJECT_NOISE`), elevating `#2` (the true CPV recall, `13/15` vs `0/15`, `lift +0.87`) to the #1 confirmed alert.
  - On `25V092000` (Tesla), Snap demoted `#3` Phantom Braking to `WATCHLIST` because random corpus controls showed `54%` phantom braking (`ctrl_fp = 6/12`), separating ubiquitous background complaints from localized defects like `#1` EPS steering (`13/13` vs `8%`, `lift +0.92`).

---

## Context-Window Ablation (`25V092000` — Tesla Model 3/Y)

Same frozen blind corpus (`5,703` complaints, `917,885` tokens), same model (`subq-savant-1.4`), varying only context strategy:

| Method | True Recall Rank (`STEERING:EPS`) | ODI `STEERING` Match | Affected MY2023 Share | Est. Size | Runtime |
|---|---:|---:|---:|---:|---:|
| **Savant 1.4 (1-pass full context)** | **#1** | **13/13 (100%)** | **7/13 (54%)** | 400 | **11.0 min** |
| **Chunked 128K Map-Reduce** (4 sampled chunks + reduce) | #3 | 14/15 (93%) | 5/15 (33%) | 174 | 15.2 min |
| **TF-IDF + MiniBatchKMeans** (zero-query) | Unranked (miss) | 0/12 (0%) | 0/12 (0%) | — | 0.1 min |

Chunking does not make discovery impossible — it **measurably degrades** ranking (`#1 → #3`), model-year concentration (`54% → 33%`), size estimation (`400 → 174`), and wall-clock latency (`11.0 → 15.2 min`), because local chunks lose global cross-year prevalence.

---

## Live Prospective 2026 Watchlist (`LIVE2026` — Hyundai Palisade, Frozen Dec 17, 2026)

To rule out pretraining memorization of historical recalls, we ran the **exact same zero-query prompt and blind Snap 1.3 protocol** on the complete anonymized complaint corpus of a 6th platform (**Hyundai Palisade, MY2020–2026**, `2,574` complaints, `410,621` real tokens, **`$0.06` at standard list rates / `$0` during free access**) frozen on **December 17, 2026**:

- **Zero hallucinated citations & post-cutoff grounding:** **130 / 130 (100%)** cited IDs exist in the corpus, including complaints filed **4 to 30 days before the freeze** (`C02568 → ODI 11785015` filed **2026-12-13**; `C02548 → ODI 11781635` filed **2026-12-02**; `C02529 → ODI 11778888` filed **2026-11-18**) that cannot exist in pretraining weights.
- **Blind in-sample calibration:** Without brand, model, or recall tokens, Savant independently rediscovered Palisade's known recent recalls (`#2` inadvertent seat-belt unlatching → `25V607000`; `#3` MY2026 power-folding seat anti-pinch entrapment, `15/15` MY2026, `lift +1.00` → `26V160000`).
- **5 live un-recalled `CONFIRM_ALERT` predictions (no open NHTSA recall or defect ODI investigation as of Dec 17, 2026):**

| Rank | Prospective Cluster (`HYUNDAI PALISADE`) | Est. Size | Un-Recalled Citations | Blind Snap 1.3 Gate (`cited` vs `ctrl FP`, `lift`) | Latest Cited NHTSA Filing |
|---:|---|---:|---:|---|---|
| **#1** | **ABS false activation with brake release on uneven pavement** (`BRAKE_STEERING`) | 320 | **12/12 (100%)** | **`CONFIRM_ALERT`** — `12/12 (100%)` vs `0/12 (0%)`, **`lift +1.00`** | `ODI 11701092` (MY2024–2025) |
| **#4** | **3.8L V6 excessive oil consumption leading to stall / seizure** (`LOSS_OF_MOTIVE_POWER`) | 160 | **14/14 (100%)** | **`CONFIRM_ALERT`** — `14/14 (100%)` vs `2/14 (14%)`, **`lift +0.86`** | `ODI 11778888` (**2026-11-18**) |
| **#6** | **Panoramic sunroof spontaneous shatter** (`DETACHMENT_ROAD_HAZARD`) | 110 | **12/15 (80%)** | **`CONFIRM_ALERT`** — `15/15 (100%)` vs `2/15 (13%)`, **`lift +0.87`** | `ODI 11775883` (**2026-11-05**) |
| **#8** | **Steering lock-up / loss of power assist after idle-stop** (`BRAKE_STEERING`) | 30 | **10/10 (100%)** | **`CONFIRM_ALERT`** — `10/10 (100%)` vs `0/10 (0%)`, **`lift +1.00`** | `ODI 11785015` (**2026-12-13**) |
| **#9** | **False forward-collision automatic braking on clear road** (`OTHER_SAFETY`) | 25 | **11/12 (92%)** | **`CONFIRM_ALERT`** — `11/12 (92%)` vs `0/12 (0%)`, **`lift +0.92`** | `ODI 11767346` (**2026-09-28**) |

---

## Limitations & Threats to Validity

1. **Pretraining knowledge leakage (mitigated via `LIVE2026` prospective run):** Recalls `25V092000` (Feb 2025) and `25V741000` (Oct 2025) are public historical events, and domain-specific complaint phrasing (*"canister purge valve"*, *"48V eTorque"*, *"Autopilot"*) can implicitly reveal the platform even after scrubbing brand/model tokens. To address this directly, we added the **`LIVE2026` Hyundai Palisade prospective watchlist** frozen on `2026-12-17`, where Savant cited real Nov–Dec 2026 NHTSA filings (`ODI 11785015`, `11781635`, `11778888`) and surfaced 5 un-recalled `CONFIRM_ALERT` mechanisms (`#1` ABS brake release on bumps, `+1.00` blind Snap lift).
2. **Sample size & single-run variance (`n = 1`):** Each campaign was evaluated once (`n = 1`, `temperature = 1`, `reasoning_effort = "low"`). No multi-seed variance bands were measured.
3. **Output truncation on `26V369000` (Ford Focus):** The initial run hit `max_tokens = 65,536` (`62,367` reasoning tokens + `3,169` output tokens), truncating mid-entry inside signal `#7`. Signals `#1–#6` were complete verbatim and scored as-is (`6/10` signals). Subsequent runs (`25V741000`, `26V448000`) used `max_tokens = 131,072`.
4. **Prompt caching on `25V741000` (Jeep):** `25V741000` was re-run after increasing `max_tokens` to `131,072`, hitting SubQ's prompt cache (`3,154,432` cached tokens, reducing runtime to `268s`).
5. **Sub-trim dilution & factory-audit recalls:** Mixing 10+ years of ICE vehicles with a small PHEV sub-trim (`25V741000`) dilutes low-volume PHEV signals when output is capped at 10 clusters. Similarly, factory-compliance recalls (`26V495000`, FMVSS 210) with ~1% consumer complaint footprint cannot be reliably discovered from owner complaints alone.
6. **Chunked ablation scope:** The 128K-chunked LLM baseline was run on `25V092000` (sampling 4 of 8 ~120K-token chunks + 1 reduce pass); TF-IDF was run on all 5 campaigns.

---

## Full Reproduction (From Scratch)

Core scripts use **Python 3.11+ standard library only** (`scikit-learn` in [requirements.txt](requirements.txt) is optional for fast TF-IDF clustering). Even the largest single-pass corpus (`3.66M` tokens on `26V369000`) fits inside SubQ's **`Start: $0` free tier (`5M ITPM` Savant / `1.2K RPM` Snap)** at `console.subq.ai`.

Official NHTSA ODI flat-file sources (auto-downloaded via `--download`):
- Complaints: `https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip`
- Recalls: `https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip`
- Investigations: `https://static.nhtsa.gov/odi/ffdd/inv/FLAT_INV.zip`

```bash
# 1. (Optional) Install scikit-learn for fast TF-IDF baseline
pip install -r requirements.txt

# 2. Download official NHTSA ZIPs and build the 5 anonymized pre-freeze corpora
python src/build_cases.py --download

# 3. Run SubQ Savant 1.4 single-pass discovery (requires SUBQ_API_KEY)
SUBQ_API_KEY=... python src/run_case.py 25V092000 low

# 4. Score citations & pre-freeze dates against ground_truth.json
python src/score_case.py 25V092000
python src/score_case.py --all

# 5. Run blind per-complaint SubQ Snap 1.3 verification gates (/v1/systemone)
SUBQ_API_KEY=... python src/snap_gates.py 25V092000

# 6. Run baselines & export dashboard data
python src/baseline_chunked.py 25V092000 --mode tfidf
SUBQ_API_KEY=... python src/baseline_chunked.py 25V092000 --mode chunked-llm --max-chunks 4
python src/export_web_data.py
```

Data: public-domain NHTSA Office of Defects Investigation (ODI) flat files (`static.nhtsa.gov/odi/ffdd/`). Code licensed under [MIT](LICENSE).
