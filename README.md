# Wildfire Risk Prediction using an LSTM-based Sequence Model

Predicts next-day Low / Medium / High wildfire risk from a 14-day trailing window of
official NASA weather (+ optional vegetation) data. Full plan: [PLAN.md](PLAN.md).

**Deadline:** Aug 3, 2026.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export FIRMS_MAP_KEY=<your-firms-map-key>   # https://firms.modaps.eosdis.nasa.gov/api/
```

## Run (real data)

```bash
# 1) FIRMS fires + POWER weather → labeled sequences (weather-only until AppEEARS lands)
python -m src.data.build_dataset

# 2) Train LSTM + MLP (time-based 60/20/20 split)
python -m src.train

# 3) Test metrics + LSTM vs MLP table
python -m src.evaluate

# 4) H2 rainfall-proxy ablation
python -m src.train --rain-only
python -m src.evaluate --rain-only

# Optional: AppEEARS point CSV for Day-1 upload
python -m src.data.download_appeears
```

## Run without API keys (smoke test)

```bash
python -m src.data.build_dataset --demo
python -m src.train
python -m src.evaluate
python -m src.predict --index 0
```

## Data sources
- **NASA FIRMS** VIIRS SNPP SP — fire ground truth
- **NASA POWER** Daily AG — T2M, RH2M, PRECTOTCORR, WS2M
- **NASA AppEEARS** MOD13Q1 / MOD11A2 — optional NDVI + LST (queue on Day 1)
