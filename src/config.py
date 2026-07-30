"""Project configuration — bbox, season, paths, hyperparameters."""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = ROOT / "outputs"

FIRMS_CSV = RAW_DIR / "firms_viirs.csv"
POWER_CACHE_DIR = RAW_DIR / "power"
APPEEARS_DIR = RAW_DIR / "appeears"
DATASET_PATH = PROCESSED_DIR / "dataset.npz"
SCALER_PATH = PROCESSED_DIR / "scaler.npz"

# ---------------------------------------------------------------------------
# Region / season (Uttarakhand + Himachal Pradesh, Mar–Jun 2021 & 2022)
# ---------------------------------------------------------------------------
BBOX = {
    "west": 75.5,   # widened west to cover Himachal Pradesh
    "south": 28.7,
    "east": 81.0,
    "north": 33.3,  # widened north to cover Himachal Pradesh
}
# FIRMS area API expects west,south,east,north
BBOX_STR = f"{BBOX['west']},{BBOX['south']},{BBOX['east']},{BBOX['north']}"

# Two fire seasons instead of one, to add data volume and vary High-risk patterns.
# download_firms.py / download_power.py loop over this list and concatenate results.
FIRMS_SEASONS = [
    ("2021-03-01", "2021-06-30"),
    ("2022-03-01", "2022-06-30"),
]
# Kept for backward compatibility with any single-range callers.
SEASON_START = FIRMS_SEASONS[0][0]
SEASON_END = FIRMS_SEASONS[-1][1]

GRID_RES = 0.25  # degrees (~25 km, matches POWER native resolution)
SEQ_LEN = 14  # trailing window length
NEG_RATIO = 4  # no-fire : fire cell-days

# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------
# Historical 2022 → Standard Processing product (NRT only covers recent months)
FIRMS_SOURCE = "VIIRS_SNPP_SP"
FIRMS_MAP_KEY = os.environ.get("FIRMS_MAP_KEY", "")
FIRMS_DAY_RANGE = 5  # API max chunk size

POWER_PARAMETERS = ["T2M", "RH2M", "PRECTOTCORR", "WS2M"]
POWER_COMMUNITY = "AG"

# Feature layout per timestep (weather-only by default; NDVI/LST appended if present)
WEATHER_FEATURES = [
    "T2M",
    "RH2M",
    "PRECTOTCORR",
    "WS2M",
    "cum_rain",
    "days_since_rain",
]
VEG_FEATURES = ["NDVI", "LST"]
RAIN_ONLY_FEATURES = ["PRECTOTCORR", "cum_rain", "days_since_rain"]

CLASS_NAMES = ["Low", "Medium", "High"]
NUM_CLASSES = 3

# Labeling thresholds (Section 7)
# Loosened from the original (HIGH_CONF=70, HIGH_COUNT=3) — the stricter bar left
# too few High-risk examples for the models to learn a decision boundary at all
# (0% High recall). This changes what "High" means; report this as a methodology note.
HIGH_CONF = 60
MED_CONF_LO = 30
HIGH_COUNT = 2

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
SEED = 42
BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 30
PATIENCE = 5
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20
# remainder → test

LSTM_HIDDEN_1 = 64
LSTM_HIDDEN_2 = 32
DROPOUT = 0.3

# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------
def require_firms_key() -> str:
    key = FIRMS_MAP_KEY.strip()
    if not key:
        raise SystemExit(
            "Set FIRMS_MAP_KEY in the environment.\n"
            "Get a free key at https://firms.modaps.eosdis.nasa.gov/api/"
        )
    return key


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, OUTPUT_DIR, POWER_CACHE_DIR, APPEEARS_DIR):
        d.mkdir(parents=True, exist_ok=True)
