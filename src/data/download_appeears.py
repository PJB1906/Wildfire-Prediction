"""AppEEARS helpers: write point CSV for upload, and load NDVI/LST when ready.

AppEEARS is async (hours-long queue). Submit the point file on Day 1 via the web UI
or REST API; drop the downloaded CSV into data/raw/appeears/ when it finishes.
Until then the pipeline runs weather-only (still valid for H1).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src import config


def write_appeears_points(centroids_csv: Path | None = None) -> Path:
    """Write a CSV of cell centroids for AppEEARS point extraction upload."""
    config.ensure_dirs()
    src = centroids_csv or (config.PROCESSED_DIR / "centroids.csv")
    if not src.exists():
        raise SystemExit(f"Missing {src}. Build the grid first.")

    cdf = pd.read_csv(src)
    out = config.APPEEARS_DIR / "uttarakhand_centroids.csv"
    # AppEEARS point format: ID, Category, Latitude, Longitude (and optional elev)
    rows = []
    for i, r in enumerate(cdf.itertuples(), 1):
        rows.append(
            {
                "ID": f"cell_{i}",
                "Category": "centroid",
                "Latitude": r.lat,
                "Longitude": r.lon,
            }
        )
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {out}")
    print(
        "Upload this in AppEEARS → Point Sample.\n"
        "Products: MOD13Q1 (NDVI), MOD11A2 (LST_Day_1km).\n"
        f"Date range: {config.SEASON_START} to {config.SEASON_END}\n"
        f"When ready, save the result CSV into {config.APPEEARS_DIR}/"
    )
    return out


def load_appeears_timeseries(path: Path | None = None) -> pd.DataFrame | None:
    """Load a downloaded AppEEARS CSV if present.

    Expected columns (flexible): Latitude/lat, Longitude/lon, Date, and
    NDVI / LST columns (names vary by product layer).
    Returns None if no file is available yet.
    """
    config.ensure_dirs()
    if path is None:
        candidates = sorted(config.APPEEARS_DIR.glob("*.csv"))
        candidates = [p for p in candidates if p.name != "uttarakhand_centroids.csv"]
        if not candidates:
            return None
        path = candidates[-1]

    df = pd.read_csv(path)
    colmap = {c.lower(): c for c in df.columns}

    def pick(*names: str) -> str | None:
        for n in names:
            if n.lower() in colmap:
                return colmap[n.lower()]
        # fuzzy: any column containing the token
        for key, orig in colmap.items():
            for n in names:
                if n.lower() in key:
                    return orig
        return None

    lat_c = pick("Latitude", "lat", "latitud")
    lon_c = pick("Longitude", "lon", "longitud")
    date_c = pick("Date", "date")
    ndvi_c = pick("NDVI", "_ndvi")
    lst_c = pick("LST_Day_1km", "LST", "lst_day")

    if not all([lat_c, lon_c, date_c]):
        print(f"AppEEARS file {path} missing lat/lon/date columns; skipping.")
        return None

    out = pd.DataFrame(
        {
            "lat": df[lat_c].astype(float).round(2),
            "lon": df[lon_c].astype(float).round(2),
            "date": pd.to_datetime(df[date_c]),
        }
    )
    out["NDVI"] = pd.to_numeric(df[ndvi_c], errors="coerce") if ndvi_c else float("nan")
    out["LST"] = pd.to_numeric(df[lst_c], errors="coerce") if lst_c else float("nan")
    # Scale MODIS NDVI if still in raw integer form
    if out["NDVI"].max(skipna=True) is not None and out["NDVI"].max(skipna=True) > 2:
        out["NDVI"] = out["NDVI"] * 0.0001
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="AppEEARS point-file helper")
    parser.add_argument(
        "--centroids",
        type=Path,
        default=config.PROCESSED_DIR / "centroids.csv",
    )
    args = parser.parse_args()
    write_appeears_points(args.centroids)


if __name__ == "__main__":
    main()
