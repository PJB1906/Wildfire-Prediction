# Wildfire Risk Prediction using an LSTM-based Sequence Model
### Multi-Source Satellite + Weather Data — Crunch Plan (Deadline: Aug 3, 2026)

**Goal:** Predict Low / Medium / High wildfire risk for a region over the next few days,
using a 14-day trailing window of environmental conditions.

> **Timeline reality check:** ~4 working days remain (Jul 30 → Aug 3). Every decision
> below is made to keep the project **finishable**, not maximal. Scope is deliberately
> cut to one region, one fire season, and one comparison — see Section 4 for what to
> drop first if you fall behind.

---

## 1. Why LSTM (the scientific justification)

Wildfire risk builds over a time window, not from a single day's snapshot — this is
literally how real Fire Weather Index (FWI) systems work operationally. A 14-day trailing
sequence (temperature trend, cumulative dryness, vegetation stress) carries information a
single-day reading cannot. The architecture choice is scientific, not decorative — and the
project **proves** this directly by comparing the LSTM against a same-features, no-time-axis
MLP baseline (Section 6).

---

## 2. Research Question & Hypotheses

**Research question:** Does modelling a 14-day trailing sequence of weather + vegetation
conditions with an LSTM improve wildfire risk classification over a single-snapshot model
using the same features?

- **H1:** LSTM achieves higher recall on the High-Risk class than an MLP trained on the
  same flattened 14-day features — because trend information (drying rate, not just
  current dryness) is what precedes real fires.
- **H2:** Cumulative rainfall / days-since-rain over the 14-day window is a stronger
  single predictor than same-day rainfall alone.

These two hypotheses are answerable within the 4-day scope and structure the report's
results section.

---

## 3. Data Sources — Official Only

All sources are direct government/agency portals. No third-party aggregators (e.g. Kaggle).

| Data | Official Source | Link | Access |
|---|---|---|---|
| Fire occurrence (ground truth) | **NASA FIRMS** (VIIRS SNPP, `VIIRS_SNPP_NRT` / archive) | firms.modaps.eosdis.nasa.gov | Free Earthdata login + API key |
| Weather (temp, humidity, rain, wind) | **NASA POWER** (Daily, Community = AG) | power.larc.nasa.gov/api/pages | Free, no auth, instant REST API |
| NDVI (vegetation) + LST (surface temp) | **NASA AppEEARS** — MOD13Q1 (NDVI) + MOD11A2 (LST) | appeears.earthdatacloud.nasa.gov | Free Earthdata login, point-extraction, **hours-long processing queue** |
| Soil moisture (skipped — see below) | NASA SMAP / NSIDC | nsidc.org/data/smap | Not used — no time budget |

**Why VIIRS over MODIS:** finer 375 m resolution → more fire points in a small state like
Uttarakhand; stick to one sensor so confidence scores stay comparable.

**Soil moisture is dropped for this deadline.** Use the already-standard literature proxy:
cumulative 14-day rainfall + days-since-last-rain, both derived free from NASA POWER. This
is a legitimate substitute, not a shortcut you need to hide — state it explicitly in the
report as a scoping decision.

---

## 4. Scope Cuts (what makes this finishable in 4 days)

| Naive version | Crunch version | Why |
|---|---|---|
| Multi-state, 5+ years | **One state, one fire season** | AppEEARS queue + POWER calls scale with points × dates |
| Region: pick 2 states | **Uttarakhand only** (bbox ≈ 28.7–31.5°N, 77.5–81.0°E) | Smaller, well-documented fire season (Mar–Jun) |
| Years: 2018–2022 | **One fire season, e.g. Mar–Jun 2022** | Cuts data volume by ~5x, still gives hundreds of fire points |
| SMAP soil moisture | **Rainfall-proxy only** | Removes a full data source + its own Earthdata queue |
| Cross-region generalization test | **Dropped** | Not enough time; single region is enough for H1/H2 |
| 5-way risk levels | **3-way (Low/Medium/High)** | Matches original scope, keep it |
| Spatial resolution: 1 km grid | **~0.25° cells (~25 km)** | Matches POWER native resolution; fewer cells → fewer API calls |

**If you fall further behind, cut in this order:** (1) drop NDVI/LST entirely, use weather-only
features — H1 is still testable; (2) reduce fire season window to 6 weeks instead of 4 months;
(3) reduce negative-sample ratio from 1:4 to 1:2 to shrink the API pull volume.

---

## 4b. Prediction task (define before writing any code)

**Task type:** next-day risk classification (not same-day detection).

- Input at day *t*: features from days `[t−13 … t]` (14-day trailing window inclusive of *t*)
- Label at day *t*: risk class for day *t+1* (will a fire occur tomorrow in this cell?)
- This keeps the project a **forecast**, which is what the viva expects — predicting
  today's fire from today's weather is detection with leakage, not prediction.

**Spatial unit:** one sample = one 0.25° grid cell × one calendar day.
Fire points from FIRMS are binned into the cell that contains them. POWER is queried at
the cell centroid. AppEEARS point extraction uses the same centroids.

**Negative sampling:** for every fire cell-day, sample ~4 no-fire cell-days from cells
that had **zero** FIRMS detections in the season (or at least none in ±7 days), drawn
uniformly across the bbox and season so the MLP/LSTM see non-fire weather regimes.

---

## 5. Data Pipeline

```
NASA FIRMS VIIRS (fire points, Uttarakhand, one season)
        │
        ▼
Build 0.25° cell × date grid
  (fire cell-days + sampled no-fire negatives, ~1:4)
        │
        ├──────────────┬──────────────
        ▼              ▼
NASA POWER          NASA AppEEARS
(14-day weather      (MOD13Q1 NDVI +
 at cell centroid)    MOD11A2 LST —
        │              submit Day 1)
        │              │
        └──────┬───────┘
               ▼
      Feature engineering
      (running rain sum, days-since-rain,
       NDVI/LST forward-fill, optional Δs)
               ▼
      Label Low / Medium / High for day t+1
      (FIRMS confidence + local density)
               ▼
   ┌───────────┴───────────┐
   ▼                       ▼
 LSTM model            MLP baseline
 (14×N sequence)       (flattened features)
   └───────────┬───────────┘
               ▼
   Evaluate on held-out final 20% of days
   (F1, High recall, H2 rainfall ablation)
```

---

## 6. Model Architecture

**Framework pick:** PyTorch (already implied by `*.pt` outputs). Do not mix TF/Keras.

**Primary model — LSTM:**
```
Input: (14 timesteps × ~8 features) per cell-day
  → LSTM(64, return_sequences=True)
  → Dropout(0.3)
  → LSTM(32)
  → Dense(16, ReLU)
  → Dense(3, Softmax)   # Low / Medium / High
```

**Baseline — MLP (same features, no time axis):**
```
Input: flattened 14×8 = 112 features
  → Dense(64, ReLU) → Dropout(0.3)
  → Dense(32, ReLU)
  → Dense(3, Softmax)
```

Both models must see **identical features and identical splits** — otherwise the
comparison does not answer H1.

Use `sklearn.utils.class_weight.compute_class_weight` (imbalance toward Low Risk).

**Default hyperparameters (freeze these; no search):**
| Knob | Value |
|---|---|
| Optimizer | Adam, lr = 1e-3 |
| Batch size | 64 |
| Epochs | 30, early stop on val loss (patience 5) |
| Loss | CrossEntropyLoss with class weights |
| Seed | 42 (numpy + torch) |

**Features per day-in-sequence (~8):**
1. T2M (temperature)
2. RH2M (relative humidity)
3. PRECTOTCORR (rainfall)
4. WS2M (wind speed)
5. Cumulative 14-day rainfall (running sum ending at that timestep)
6. Days since last rain (cap at 14)
7. NDVI (forward-filled between 16-day MOD13Q1 updates)
8. LST (forward-filled between 8-day MOD11A2 updates)

**Preprocessing (do not skip):**
- Z-score normalize using **train-split statistics only**, then apply to val/test
- Drop or impute POWER missing (`-999`) — prefer forward-fill within the 14-day window,
  else drop the sample
- Optional but cheap: add ΔT2M and ΔNDVI (day *t* − day *t−1*) as 2 extra channels if
  weather-only path needs a stronger trend signal for H1

---

## 7. Labeling Scheme

Labels are for **day t+1** in that grid cell, derived from FIRMS detections on t+1.
Classes are assigned in priority order (first match wins) so they are mutually exclusive:

1. **High:** ≥1 detection in the cell on t+1 with confidence ≥ 70%, **or** ≥3 detections
   in the cell on t+1 at any confidence
2. **Medium:** ≥1 detection in the cell on t+1 with confidence 30–69%, **or** ≥1 detection
   in an adjacent cell (8-neighborhood) on t+1
3. **Low:** no detections in the cell or its neighbors on t+1

Confidence &lt; 30% alone does **not** create Medium/High — treat as noise unless the
≥3-detection High rule fires. Document this threshold choice in the report.

> Do **not** use "fire history earlier in the season" as a Medium label — that leaks
> seasonal prevalence into the label and muddies H1. History belongs in features if at
> all, not in the target.

---

## 8. Evaluation

| Metric | Why it matters |
|---|---|
| Per-class F1 | Standard multi-class check |
| **Recall on High-Risk class** | Missing a real fire is the costly error — headline metric |
| Confusion matrix | Shows where Medium/High get confused (expected — it's the hard boundary) |
| **LSTM vs MLP comparison table** | Directly answers H1 — the core research contribution |
| Rainfall-proxy ablation | Directly answers H2 (see below) |

**Train / val / test — time-based, never shuffled:**
- Sort samples by date
- Train: first 60% of days · Val: next 20% · Test: final 20%
- Early stopping uses val; **report metrics only on test**
- Random shuffling leaks future information — examiners specifically check for this

**H2 method (be explicit):** train two LSTMs on the same splits —
(A) full feature set, (B) only cumulative-rain + days-since-rain (+ raw PRECTOTCORR).
Compare High-Risk recall and macro-F1. Separately, report a quick univariate check:
correlation / mutual information of (days-since-rain) vs (same-day PRECTOTCORR) with
the High label — that is the "stronger single predictor" claim.

**Success bar for H1 (pre-commit so results aren't post-hoc):**
LSTM High-Risk recall ≥ MLP High-Risk recall by a clear margin on test
(target: **+5 percentage points**). If the gap is smaller, report it honestly and discuss
why (short season, coarse grid, weather-only fallback).

---

## 9. Requirements

### Accounts (do this in the next hour)
- [ ] NASA Earthdata login — urs.earthdata.nasa.gov (needed for FIRMS + AppEEARS)
- [ ] FIRMS API key — firms.modaps.eosdis.nasa.gov/api/ (instant after Earthdata login)
- [ ] Submit AppEEARS point-extraction request **today** — it has the longest queue
      (products: MOD13Q1 NDVI + MOD11A2 LST; same cell centroids as POWER)

### Software
- Python 3.10+
- `pandas`, `numpy` — data wrangling
- `requests` — API calls (FIRMS, POWER)
- `torch` — LSTM + MLP
- `scikit-learn` — class weights, metrics, confusion matrix, train stats helpers
- `matplotlib` — comparison charts
- Pin versions in `requirements.txt` once installed

### Compute
- No GPU strictly required — this is a small tabular/sequence model, trains in minutes on CPU.
- Google Colab free tier is more than enough if needed.

### Suggested repo layout
```
camp/
├── PLAN.md
├── README.md
├── requirements.txt
├── data/                  # gitignored raw + processed
│   ├── raw/               # FIRMS CSV, POWER JSON, AppEEARS downloads
│   └── processed/         # arrays / parquet ready for DataLoader
├── notebooks/             # optional EDA only — logic lives in src/
└── src/
    ├── config.py          # bbox, dates, paths, hyperparams, seed
    ├── data/
    │   ├── download_firms.py
    │   ├── download_power.py
    │   ├── download_appeears.py
    │   └── build_dataset.py
    ├── models/
    │   ├── lstm.py
    │   └── mlp.py
    ├── train.py
    ├── evaluate.py
    └── predict.py
```

---

## 10. Day-by-Day Plan (Jul 30 → Aug 3)

| Day | Date | Tasks |
|---|---|---|
| **Day 1** | Jul 30 (today) | Create Earthdata account + FIRMS API key. Lock bbox + season (Uttarakhand, Mar–Jun 2022). Pull FIRMS VIIRS points. **Submit AppEEARS request immediately** (longest lag — don't wait). Scaffold `src/config.py` + POWER download script. |
| **Day 2** | Jul 31 | Build cell/date grid (fire + 1:4 negatives). Pull full 14-day POWER windows for every centroid. Check AppEEARS status; download if ready. If delayed, proceed weather-only and backfill NDVI/LST later. |
| **Day 3** | Aug 1 | Feature engineering + labels (Section 7). Time-based 60/20/20 split. Train LSTM + MLP with class weights + early stopping. Run rainfall-proxy ablation for H2. |
| **Day 4** | Aug 2 | Test-set evaluation (F1, High recall, confusion matrix). LSTM-vs-MLP table. Write results tied to H1/H2 + limitations. Draft report. |
| **Submission** | Aug 3 | Buffer — polish figures, fix bugs, citations, submit. |

---

## 11. Expected Outcomes

1. Trained models: `lstm_wildfire.pt`, `mlp_baseline.pt` (+ optional `lstm_rain_only.pt`)
2. **Comparison table** — LSTM vs MLP, per-class F1 and High-Risk recall (the headline result)
3. **Ablation result** — rainfall-proxy-only vs full-feature LSTM (answers H2)
4. Confusion matrix + a short written explanation of Medium/High boundary confusion
5. A defensible, fully-sourced dataset (FIRMS + POWER + AppEEARS, all official, all citable)
6. Short limitations paragraph (single state/season, no soil moisture, coarse 0.25° grid)

---

## 12. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| AppEEARS queue still pending on Day 2 | Fall back to weather-only features; H1 still valid |
| Too few High labels after filtering | Lower High confidence floor from 70 → 60, or widen season by 2 weeks |
| POWER rate / volume limits | Cache responses to disk; query by centroid not by every FIRMS point |
| Class collapse (model predicts all Low) | Confirm class weights; check label counts before training |
| Time leakage | Enforce date-sorted split; never fit scaler on full dataset |
| Negative samples too easy (desert-like cells) | Sample negatives from vegetated / historically fire-prone cells when possible |

---

## 13. Report / viva checklist (minimum)

- [ ] Research question + H1/H2 stated up front
- [ ] Data sources cited with product names (VIIRS, POWER Daily AG, MOD13Q1, MOD11A2)
- [ ] Explicit scoping: why one state, why rainfall proxy, why 0.25° grid
- [ ] Method: next-day prediction, 14-day window, architectures, time-based split
- [ ] Results: comparison table + confusion matrices + H2 ablation
- [ ] Discussion: did H1 hold? where Medium/High confuse; limitations
- [ ] One-line summary (Section 14) usable as abstract closer

---

## 14. One-Line Summary (for report/viva)

> A 14-day trailing-window LSTM predicts next-day Low/Medium/High wildfire risk from
> official NASA weather and vegetation data, and is shown — via direct comparison against
> a same-feature MLP baseline — to outperform snapshot-based prediction on the metric that
> matters most: recall on High-Risk days.
