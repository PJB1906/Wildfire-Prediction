"""Download NASA POWER daily weather at grid-cell centroids."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src import config
from src.http_util import get


def power_cache_path(lat: float, lon: float) -> Path:
    return config.POWER_CACHE_DIR / f"lat{lat:.2f}_lon{lon:.2f}.json"


def fetch_power_point(lat: float, lon: float, force: bool = False) -> pd.DataFrame:
    """Daily T2M, RH2M, PRECTOTCORR, WS2M for one centroid (cached as JSON)."""
    config.ensure_dirs()
    cache = power_cache_path(lat, lon)
    if cache.exists() and not force:
        payload = json.loads(cache.read_text())
    else:
        # Extend start back by SEQ_LEN so every season day has a full trailing window
        start = (
            pd.Timestamp(config.SEASON_START) - pd.Timedelta(days=config.SEQ_LEN)
        ).strftime("%Y%m%d")
        end = pd.Timestamp(config.SEASON_END).strftime("%Y%m%d")
        params = {
            "parameters": ",".join(config.POWER_PARAMETERS),
            "community": config.POWER_COMMUNITY,
            "longitude": f"{lon:.4f}",
            "latitude": f"{lat:.4f}",
            "start": start,
            "end": end,
            "format": "JSON",
        }
        url = "https://power.larc.nasa.gov/api/temporal/daily/point"
        resp = get(url, params=params)
        resp.raise_for_status()
        payload = resp.json()
        cache.write_text(json.dumps(payload))
        time.sleep(0.25)

    props = payload["properties"]["parameter"]
    dates = sorted(props[config.POWER_PARAMETERS[0]].keys())
    rows = []
    for d in dates:
        row = {"date": pd.Timestamp(d)}
        for p in config.POWER_PARAMETERS:
            val = props[p][d]
            # POWER uses -999 for missing
            row[p] = float("nan") if val == -999 else float(val)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def download_power_for_centroids(
    centroids: list[tuple[float, float]], force: bool = False
) -> dict[tuple[float, float], pd.DataFrame]:
    out: dict[tuple[float, float], pd.DataFrame] = {}
    for i, (lat, lon) in enumerate(centroids, 1):
        print(f"POWER [{i}/{len(centroids)}] lat={lat:.2f} lon={lon:.2f}")
        out[(lat, lon)] = fetch_power_point(lat, lon, force=force)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Download NASA POWER for cell centroids")
    parser.add_argument(
        "--centroids",
        type=Path,
        default=config.PROCESSED_DIR / "centroids.csv",
        help="CSV with lat,lon columns (written by build_dataset)",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not args.centroids.exists():
        raise SystemExit(
            f"Missing {args.centroids}. Run build_dataset first (or pass --centroids)."
        )
    cdf = pd.read_csv(args.centroids)
    pairs = [(float(r.lat), float(r.lon)) for r in cdf.itertuples()]
    download_power_for_centroids(pairs, force=args.force)


if __name__ == "__main__":
    main()
