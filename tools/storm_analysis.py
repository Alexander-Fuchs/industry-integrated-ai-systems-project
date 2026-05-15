"""Regional severe-weather statistics - adapted from Project 2.

Downloads the NOAA Storm Events Database (2020-2024) and provides tornado
and severe-weather summaries by state and US Census region.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

NOAA_INDEX_URL = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
TARGET_YEARS = (2020, 2021, 2022, 2023, 2024)
FILENAME_PATTERN = re.compile(r"StormEvents_details-ftp_v1\.0_d(\d{4})_c\d+\.csv\.gz")

US_CENSUS_REGIONS = {
    "CONNECTICUT": "Northeast", "MAINE": "Northeast", "MASSACHUSETTS": "Northeast",
    "NEW HAMPSHIRE": "Northeast", "RHODE ISLAND": "Northeast", "VERMONT": "Northeast",
    "NEW JERSEY": "Northeast", "NEW YORK": "Northeast", "PENNSYLVANIA": "Northeast",
    "ILLINOIS": "Midwest", "INDIANA": "Midwest", "MICHIGAN": "Midwest",
    "OHIO": "Midwest", "WISCONSIN": "Midwest", "IOWA": "Midwest",
    "KANSAS": "Midwest", "MINNESOTA": "Midwest", "MISSOURI": "Midwest",
    "NEBRASKA": "Midwest", "NORTH DAKOTA": "Midwest", "SOUTH DAKOTA": "Midwest",
    "DELAWARE": "South", "FLORIDA": "South", "GEORGIA": "South",
    "MARYLAND": "South", "NORTH CAROLINA": "South", "SOUTH CAROLINA": "South",
    "VIRGINIA": "South", "DISTRICT OF COLUMBIA": "South", "WEST VIRGINIA": "South",
    "ALABAMA": "South", "KENTUCKY": "South", "MISSISSIPPI": "South",
    "TENNESSEE": "South", "ARKANSAS": "South", "LOUISIANA": "South",
    "OKLAHOMA": "South", "TEXAS": "South",
    "ARIZONA": "West", "COLORADO": "West", "IDAHO": "West",
    "MONTANA": "West", "NEVADA": "West", "NEW MEXICO": "West",
    "UTAH": "West", "WYOMING": "West", "ALASKA": "West",
    "CALIFORNIA": "West", "HAWAII": "West", "OREGON": "West",
    "WASHINGTON": "West",
}

_DAMAGE_MULTIPLIERS = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}


def _parse_damage(value) -> float:
    """Convert NOAA damage strings like '55.00K' to USD float."""
    if pd.isna(value) or str(value).strip() == "":
        return np.nan
    s = str(value).strip().upper()
    for suffix, mult in _DAMAGE_MULTIPLIERS.items():
        if s.endswith(suffix):
            try:
                return float(s[:-1]) * mult
            except ValueError:
                return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


class StormAnalysis:
    """Provides severe-weather risk summaries from NOAA Storm Events data."""

    def __init__(self):
        self._storms_df: pd.DataFrame | None = None

    # --- data loading (cached) ---

    @staticmethod
    def _latest_remote_filenames(years) -> dict:
        resp = requests.get(NOAA_INDEX_URL, timeout=30)
        resp.raise_for_status()
        best: dict[int, str] = {}
        for match in FILENAME_PATTERN.finditer(resp.text):
            yr = int(match.group(1))
            if yr in years:
                best[yr] = match.group(0)
        return best

    def _download(self) -> dict[int, Path]:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        paths = {y: DATA_DIR / f"storm_events_{y}.csv.gz" for y in TARGET_YEARS}
        missing = [y for y, p in paths.items() if not p.exists()]

        if missing:
            remote = self._latest_remote_filenames(missing)
            for yr in missing:
                if yr not in remote:
                    continue
                url = NOAA_INDEX_URL + remote[yr]
                print(f"[{yr}] Downloading {url} ...")
                r = requests.get(url, stream=True, timeout=60)
                r.raise_for_status()
                with paths[yr].open("wb") as f:
                    for chunk in r.iter_content(8192):
                        f.write(chunk)

        return paths

    def _load(self) -> pd.DataFrame:
        if self._storms_df is not None:
            return self._storms_df

        paths = self._download()
        frames = []
        for yr in sorted(paths):
            if paths[yr].exists():
                frames.append(pd.read_csv(paths[yr], compression="gzip", low_memory=False))
        df = pd.concat(frames, ignore_index=True)
        df["REGION"] = df["STATE"].map(US_CENSUS_REGIONS)
        df["DAMAGE_PROPERTY_USD"] = df["DAMAGE_PROPERTY"].map(_parse_damage)
        self._storms_df = df
        return df

    # --- public tool method ---

    def get_storm_risk(self, state: str) -> str:
        """Return tornado and severe-weather statistics for a US state.

        *state* can be a full name ('Oklahoma') or abbreviation ('OK').
        """
        try:
            df = self._load()

            # match on full state name (uppercased in the dataset)
            state_upper = state.upper().strip()
            # handle two-letter codes by finding the full name
            if len(state_upper) <= 2:
                from us import states as _us  # noqa: F401 - optional
                state_upper = _us.lookup(state_upper).name.upper()
            # fallback: just try directly
            state_df = df[df["STATE"] == state_upper]

            if state_df.empty:
                # try partial match
                matches = df[df["STATE"].str.contains(state_upper, na=False)]
                if matches.empty:
                    return json.dumps({"error": f"No storm data found for '{state}'"})
                state_df = matches
                state_upper = state_df["STATE"].iloc[0]

            region = US_CENSUS_REGIONS.get(state_upper, "Unknown")

            # tornado subset
            tornadoes = state_df[state_df["EVENT_TYPE"] == "Tornado"]
            tornado_damage = tornadoes["DAMAGE_PROPERTY_USD"].dropna()
            tornado_with_damage = tornado_damage[tornado_damage > 0]

            # top event types
            top_events = (
                state_df["EVENT_TYPE"]
                .value_counts()
                .head(5)
                .to_dict()
            )

            # yearly tornado counts
            yearly = (
                tornadoes.groupby("YEAR").size()
                .to_dict()
            )
            yearly = {str(k): int(v) for k, v in yearly.items()}

            result = {
                "state": state_upper.title(),
                "region": region,
                "years_covered": f"{min(TARGET_YEARS)}-{max(TARGET_YEARS)}",
                "total_severe_events": int(len(state_df)),
                "top_event_types": {k: int(v) for k, v in top_events.items()},
                "tornado_stats": {
                    "total_count": int(len(tornadoes)),
                    "yearly_counts": yearly,
                    "avg_per_year": round(len(tornadoes) / len(TARGET_YEARS), 1),
                    "with_property_damage": int(len(tornado_with_damage)),
                    "median_damage_usd": round(float(tornado_with_damage.median()), 0)
                    if len(tornado_with_damage) > 0 else None,
                    "max_damage_usd": round(float(tornado_with_damage.max()), 0)
                    if len(tornado_with_damage) > 0 else None,
                },
                "region_context": self._region_summary(region),
            }
            return json.dumps(result)
        except ImportError:
            # 'us' package not installed, try without abbreviation lookup
            return json.dumps({"error": f"Could not resolve state '{state}'. Use the full state name."})
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    def _region_summary(self, region: str) -> dict:
        """Quick comparison: how does this region rank for tornado activity?"""
        df = self._load()
        tornadoes = df[df["EVENT_TYPE"] == "Tornado"]
        by_region = tornadoes.groupby("REGION").size().sort_values(ascending=False)
        total = int(by_region.sum())
        return {
            "region_tornado_counts": {k: int(v) for k, v in by_region.items()},
            "total_us_tornadoes": total,
            "region_share_pct": round(float(by_region.get(region, 0)) / total * 100, 1)
            if total > 0 else 0,
        }
