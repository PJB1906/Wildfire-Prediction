"""Build the labeled 14-day sequence dataset from FIRMS + POWER (+ optional AppEEARS)."""

from __future__ import annotations

import argparse
from typing import Iterable

import numpy as np
import pandas as pd

from src import config
from src.data.download_appeears import load_appeears_timeseries, write_appeears_points
from src.data.download_firms import download_firms
from src.data.download_power import download_power_for_centroids


def cell_id(lat: float, lon: float) -> tuple[float, float]:
    """Snap lat/lon to grid-cell southwest corner, then return cell centroid."""
    res = config.GRID_RES
    i = np.floor((lat - config.BBOX["south"]) / res)
    j = np.floor((lon - config.BBOX["west"]) / res)
    south = config.BBOX["south"] + i * res
    west = config.BBOX["west"] + j * res
    return (round(float(south + res / 2), 4), round(float(west + res / 2), 4))


def build_grid_centroids() -> list[tuple[float, float]]:
    res = config.GRID_RES
    lats = np.arange(config.BBOX["south"] + res / 2, config.BBOX["north"], res)
    lons = np.arange(config.BBOX["west"] + res / 2, config.BBOX["east"], res)
    return [(round(float(la), 4), round(float(lo), 4)) for la in lats for lo in lons]


def prepare_firms(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize FIRMS columns and attach cell centroids."""
    cols = {c.lower(): c for c in df.columns}
    lat_c = cols.get("latitude") or cols.get("lat")
    lon_c = cols.get("longitude") or cols.get("lon")
    date_c = cols.get("acq_date") or cols.get("date")
    conf_c = cols.get("confidence")
    if not all([lat_c, lon_c, date_c, conf_c]):
        raise ValueError(f"Unexpected FIRMS columns: {list(df.columns)}")

    out = pd.DataFrame(
        {
            "lat": df[lat_c].astype(float),
            "lon": df[lon_c].astype(float),
            "date": pd.to_datetime(df[date_c]).dt.normalize(),
            "confidence": _parse_confidence(df[conf_c]),
        }
    )
    cells = out.apply(lambda r: cell_id(r.lat, r.lon), axis=1)
    out["cell_lat"] = cells.map(lambda x: x[0])
    out["cell_lon"] = cells.map(lambda x: x[1])
    return out


def _parse_confidence(series: pd.Series) -> pd.Series:
    """VIIRS uses l/n/h (or low/nominal/high); some products use 0–100 ints."""

    def one(v):
        if isinstance(v, str):
            m = {"l": 20, "low": 20, "n": 50, "nominal": 50, "h": 80, "high": 80}
            key = v.strip().lower()
            if key in m:
                return m[key]
        try:
            return float(v)
        except (TypeError, ValueError):
            return 50.0

    return series.map(one).astype(float)


def daily_cell_stats(firms: pd.DataFrame) -> pd.DataFrame:
    """Per cell-day: detection count, max confidence."""
    g = (
        firms.groupby(["cell_lat", "cell_lon", "date"])
        .agg(n_dets=("confidence", "size"), max_conf=("confidence", "max"))
        .reset_index()
    )
    return g


def neighbor_cells(lat: float, lon: float) -> list[tuple[float, float]]:
    res = config.GRID_RES
    out = []
    for dlat in (-res, 0, res):
        for dlon in (-res, 0, res):
            if dlat == 0 and dlon == 0:
                continue
            nlat, nlon = round(lat + dlat, 4), round(lon + dlon, 4)
            if (
                config.BBOX["south"] <= nlat <= config.BBOX["north"]
                and config.BBOX["west"] <= nlon <= config.BBOX["east"]
            ):
                out.append((nlat, nlon))
    return out


def label_for_cell_day(
    cell_lat: float,
    cell_lon: float,
    day: pd.Timestamp,
    stats: pd.DataFrame,
    stats_index: dict,
) -> int:
    """Return 0=Low, 1=Medium, 2=High for day (t+1)."""
    key = (cell_lat, cell_lon, pd.Timestamp(day).normalize())
    row = stats_index.get(key)
    n_dets = int(row.n_dets) if row is not None else 0
    max_conf = float(row.max_conf) if row is not None else 0.0

    if (n_dets >= 1 and max_conf >= config.HIGH_CONF) or n_dets >= config.HIGH_COUNT:
        return 2
    if n_dets >= 1 and max_conf >= config.MED_CONF_LO:
        return 1

    # Adjacent-cell fire on the same day → Medium
    for nlat, nlon in neighbor_cells(cell_lat, cell_lon):
        nkey = (nlat, nlon, pd.Timestamp(day).normalize())
        if nkey in stats_index:
            return 1
    return 0


def engineer_weather(weather: pd.DataFrame) -> pd.DataFrame:
    """Add cumulative rain and days-since-rain; forward-fill missings lightly."""
    w = weather.copy().sort_values("date").reset_index(drop=True)
    for c in config.POWER_PARAMETERS:
        w[c] = w[c].ffill().bfill()
    rain = w["PRECTOTCORR"].fillna(0.0).clip(lower=0)
    w["cum_rain"] = rain.rolling(config.SEQ_LEN, min_periods=1).sum()
    since = []
    last = -999
    for i, r in enumerate(rain.tolist()):
        if r > 0.1:
            last = i
        since.append(config.SEQ_LEN if last < 0 else min(config.SEQ_LEN, i - last))
    w["days_since_rain"] = since
    return w


def merge_vegetation(
    weather: pd.DataFrame, veg: pd.DataFrame | None, lat: float, lon: float
) -> pd.DataFrame:
    w = weather.copy()
    if veg is None or veg.empty:
        w["NDVI"] = np.nan
        w["LST"] = np.nan
        return w
    v = veg[(veg["lat"] == round(lat, 2)) & (veg["lon"] == round(lon, 2))].copy()
    if v.empty:
        # try nearest rounding already applied; still empty
        w["NDVI"] = np.nan
        w["LST"] = np.nan
        return w
    v = v.sort_values("date")
    merged = pd.merge_asof(
        w.sort_values("date"),
        v[["date", "NDVI", "LST"]].sort_values("date"),
        on="date",
        direction="backward",
    )
    merged["NDVI"] = merged["NDVI"].ffill().bfill()
    merged["LST"] = merged["LST"].ffill().bfill()
    return merged


def sample_cell_days(
    fire_cell_days: pd.DataFrame,
    all_centroids: list[tuple[float, float]],
    season_days: Iterable[pd.Timestamp],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Fire cell-days + NEG_RATIO negatives from every other cell-day.

    Negatives may come from cells that burned on other days. Drawing them only
    from never-burned cells would let a model score well by recognising places.
    """
    fire_keys = {
        (r.cell_lat, r.cell_lon, pd.Timestamp(r.date)) for r in fire_cell_days.itertuples()
    }
    candidates = [
        (lat, lon, pd.Timestamp(day))
        for lat, lon in all_centroids
        for day in season_days
        if (lat, lon, pd.Timestamp(day)) not in fire_keys
    ]
    n_neg = min(len(fire_cell_days) * config.NEG_RATIO, len(candidates))
    picked = rng.choice(len(candidates), size=n_neg, replace=False)
    neg = pd.DataFrame(
        [candidates[i] for i in picked], columns=["cell_lat", "cell_lon", "date"]
    )
    pos = fire_cell_days[["cell_lat", "cell_lon", "date"]].copy()
    pos["is_fire_seed"] = 1
    neg["is_fire_seed"] = 0
    return pd.concat([pos, neg], ignore_index=True).drop_duplicates(
        subset=["cell_lat", "cell_lon", "date"]
    )


def build_sequences(
    samples: pd.DataFrame,
    power: dict[tuple[float, float], pd.DataFrame],
    stats: pd.DataFrame,
    veg: pd.DataFrame | None,
    feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    stats_index = {
        (r.cell_lat, r.cell_lon, pd.Timestamp(r.date).normalize()): r
        for r in stats.itertuples()
    }
    season_ranges = [
        (pd.Timestamp(s), pd.Timestamp(e)) for s, e in config.FIRMS_SEASONS
    ]

    def _label_day_in_season(label_day: pd.Timestamp) -> bool:
        return any(s <= label_day <= e for s, e in season_ranges)

    X_list, y_list, dates, lats, lons = [], [], [], [], []
    for r in samples.itertuples():
        lat, lon = float(r.cell_lat), float(r.cell_lon)
        t = pd.Timestamp(r.date).normalize()
        # Input window ends at day t; label is day t+1
        label_day = t + pd.Timedelta(days=1)
        if not _label_day_in_season(label_day):
            continue
        w = power.get((lat, lon))
        if w is None:
            continue
        w = engineer_weather(w)
        w = merge_vegetation(w, veg, lat, lon)
        start = t - pd.Timedelta(days=config.SEQ_LEN - 1)
        window = w[(w["date"] >= start) & (w["date"] <= t)]
        if len(window) < config.SEQ_LEN:
            continue
        window = window.tail(config.SEQ_LEN)
        feats = window[feature_names].to_numpy(dtype=np.float32)
        if np.isnan(feats).any():
            # weather-only path: drop veg columns if all nan
            continue
        y = label_for_cell_day(lat, lon, label_day, stats, stats_index)
        X_list.append(feats)
        y_list.append(y)
        dates.append(np.datetime64(t.date()))
        lats.append(lat)
        lons.append(lon)

    if not X_list:
        raise RuntimeError("No sequences built — check POWER cache and date coverage.")

    return (
        np.stack(X_list),
        np.asarray(y_list, dtype=np.int64),
        np.asarray(dates),
        np.asarray(lats, dtype=np.float32),
        np.asarray(lons, dtype=np.float32),
    )


def build_dataset(force_firms: bool = False, force_power: bool = False) -> None:
    config.ensure_dirs()
    rng = np.random.default_rng(config.SEED)

    print("=== FIRMS ===")
    firms_raw = download_firms(force=force_firms)
    firms = prepare_firms(firms_raw)
    stats = daily_cell_stats(firms)
    print(f"Fire cell-days: {len(stats)}")

    centroids = build_grid_centroids()
    pd.DataFrame(centroids, columns=["lat", "lon"]).to_csv(
        config.PROCESSED_DIR / "centroids.csv", index=False
    )
    write_appeears_points()

    # Seed samples: every fire cell-day whose *next* day is still in season,
    # using the fire day as label day → sample date = label_day - 1
    fire_seeds = stats.copy()
    fire_seeds["label_date"] = fire_seeds["date"]
    fire_seeds["date"] = fire_seeds["label_date"] - pd.Timedelta(days=1)

    # Restrict to actual fire-season windows (avoids leaking the off-season
    # gap between years into training when SEASON_START/END span multiple years)
    season_ranges = [
        (pd.Timestamp(s), pd.Timestamp(e)) for s, e in config.FIRMS_SEASONS
    ]

    def _in_any_season(dates: pd.Series) -> pd.Series:
        mask = pd.Series(False, index=dates.index)
        for s, e in season_ranges:
            mask |= (dates >= s) & (dates <= e)
        return mask

    fire_seeds = fire_seeds[
        _in_any_season(fire_seeds["date"]) & _in_any_season(fire_seeds["label_date"])
    ]

    season_days = pd.DatetimeIndex([])
    sample_days_list = []
    for s, e in season_ranges:
        days = pd.date_range(s, e, freq="D")
        season_days = season_days.append(days)
        sample_days_list.append(days[:-1])  # need t+1 inside that season
    sample_days = pd.DatetimeIndex(np.concatenate(sample_days_list))
    samples = sample_cell_days(
        fire_seeds.rename(columns={"date": "date"}),
        centroids,
        sample_days,
        rng,
    )
    print(f"Sample cell-days (incl. negatives): {len(samples)}")

    needed = sorted(
        {(float(r.cell_lat), float(r.cell_lon)) for r in samples.itertuples()}
    )
    print(f"=== POWER ({len(needed)} centroids) ===")
    power = download_power_for_centroids(needed, force=force_power)

    veg = load_appeears_timeseries()
    feature_names = list(config.WEATHER_FEATURES)
    if veg is not None:
        # Only add veg features if we actually have values for some points
        if veg[["NDVI", "LST"]].notna().any().any():
            feature_names = feature_names + config.VEG_FEATURES
            print(f"Using vegetation features from AppEEARS ({len(veg)} rows)")
        else:
            print("AppEEARS loaded but empty values — weather-only")
            veg = None
    else:
        print("No AppEEARS download yet — weather-only features (OK for H1)")

    # If veg features requested but many NaNs, strip them for robustness
    try:
        X, y, dates, lats, lons = build_sequences(
            samples, power, stats, veg, feature_names
        )
    except RuntimeError:
        if veg is not None:
            print(
                "No sequences with vegetation features (likely NDVI/LST coverage "
                "gaps) — retrying weather-only."
            )
            feature_names = list(config.WEATHER_FEATURES)
            X, y, dates, lats, lons = build_sequences(
                samples, power, stats, None, feature_names
            )
        else:
            raise

    # Drop veg dims if still mostly missing (safety)
    if any(f in feature_names for f in config.VEG_FEATURES):
        # rebuild without veg if >30% samples had to be skipped already handled;
        # check nan in unused path — sequences already filtered
        pass

    print(f"Dataset: X={X.shape}, y distribution={dict(zip(*np.unique(y, return_counts=True)))}")
    np.savez_compressed(
        config.DATASET_PATH,
        X=X,
        y=y,
        dates=dates,
        lats=lats,
        lons=lons,
        feature_names=np.asarray(feature_names),
    )
    print(f"Wrote {config.DATASET_PATH}")


def build_demo_dataset(n_samples: int = 800) -> None:
    """Synthetic dataset so train/eval can run without API keys."""
    config.ensure_dirs()
    rng = np.random.default_rng(config.SEED)
    feature_names = list(config.WEATHER_FEATURES)
    n_feat = len(feature_names)
    X = rng.normal(size=(n_samples, config.SEQ_LEN, n_feat)).astype(np.float32)
    # Inject a drying trend correlated with High labels
    y = rng.choice([0, 1, 2], size=n_samples, p=[0.6, 0.25, 0.15]).astype(np.int64)
    for i, label in enumerate(y):
        if label == 2:
            X[i, :, 4] = np.linspace(20, 2, config.SEQ_LEN)  # cum_rain dropping
            X[i, :, 5] = np.linspace(1, 14, config.SEQ_LEN)  # days since rain
        elif label == 0:
            X[i, :, 4] = np.linspace(5, 40, config.SEQ_LEN)
            X[i, :, 5] = np.linspace(5, 0, config.SEQ_LEN)
    start = pd.Timestamp(config.SEASON_START)
    dates = np.asarray(
        [np.datetime64((start + pd.Timedelta(days=int(i % 100))).date()) for i in range(n_samples)]
    )
    # sort by date for time-based split realism
    order = np.argsort(dates)
    X, y, dates = X[order], y[order], dates[order]
    lats = rng.uniform(config.BBOX["south"], config.BBOX["north"], n_samples).astype(
        np.float32
    )
    lons = rng.uniform(config.BBOX["west"], config.BBOX["east"], n_samples).astype(
        np.float32
    )
    np.savez_compressed(
        config.DATASET_PATH,
        X=X,
        y=y,
        dates=dates,
        lats=lats,
        lons=lons,
        feature_names=np.asarray(feature_names),
    )
    print(f"Demo dataset → {config.DATASET_PATH}  X={X.shape}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build wildfire risk dataset")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Build a synthetic dataset (no API keys needed)",
    )
    parser.add_argument("--force-firms", action="store_true")
    parser.add_argument("--force-power", action="store_true")
    args = parser.parse_args()
    if args.demo:
        build_demo_dataset()
    else:
        build_dataset(force_firms=args.force_firms, force_power=args.force_power)


if __name__ == "__main__":
    main()
