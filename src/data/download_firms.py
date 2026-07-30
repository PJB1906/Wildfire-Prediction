"""Download NASA FIRMS VIIRS active-fire points for the study bbox/season."""

from __future__ import annotations

import argparse
import io
import time
from datetime import datetime, timedelta

import pandas as pd

from src import config
from src.http_util import get


def _daterange_chunks(start: str, end: str, chunk_days: int):
    cur = datetime.strptime(start, "%Y-%m-%d").date()
    last = datetime.strptime(end, "%Y-%m-%d").date()
    while cur <= last:
        span = min(chunk_days, (last - cur).days + 1)
        yield cur.isoformat(), span
        cur = cur + timedelta(days=span)


def download_firms(map_key: str | None = None, force: bool = False) -> pd.DataFrame:
    """Pull VIIRS SP detections in FIRMS_DAY_RANGE chunks and cache to CSV."""
    config.ensure_dirs()
    if config.FIRMS_CSV.exists() and not force:
        print(f"Using cached {config.FIRMS_CSV}")
        return pd.read_csv(config.FIRMS_CSV)

    key = map_key or config.require_firms_key()
    frames: list[pd.DataFrame] = []

    for season_start, season_end in config.FIRMS_SEASONS:
        for date_str, span in _daterange_chunks(
            season_start, season_end, config.FIRMS_DAY_RANGE
        ):
            url = (
                f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
                f"{key}/{config.FIRMS_SOURCE}/{config.BBOX_STR}/{span}/{date_str}"
            )
            print(f"FIRMS {date_str} (+{span - 1}d) …")
            resp = get(url)
            resp.raise_for_status()
            text = resp.text.strip()
            if not text or text.lower().startswith("invalid") or "error" in text.lower()[:80]:
                raise RuntimeError(f"FIRMS API error for {date_str}: {text[:200]}")
            # Empty result still returns a header-only CSV
            chunk = pd.read_csv(io.StringIO(text))
            if len(chunk) == 0:
                print("  (no fires)")
            else:
                print(f"  {len(chunk)} detections")
                frames.append(chunk)
            time.sleep(0.4)  # be polite to the API

    if not frames:
        raise RuntimeError(
            "No FIRMS detections returned for this bbox/season. "
            "Check MAP_KEY, source (VIIRS_SNPP_SP), and date availability."
        )

    df = pd.concat(frames, ignore_index=True).drop_duplicates()
    df.to_csv(config.FIRMS_CSV, index=False)
    print(f"Wrote {len(df)} rows → {config.FIRMS_CSV}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Download NASA FIRMS VIIRS fires")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    parser.add_argument("--map-key", default=None, help="Override FIRMS_MAP_KEY env var")
    args = parser.parse_args()
    download_firms(map_key=args.map_key, force=args.force)


if __name__ == "__main__":
    main()
