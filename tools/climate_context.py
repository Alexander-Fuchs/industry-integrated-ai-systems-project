"""Historical climate context - adapted from Project 1.

Downloads and summarises Berkeley Earth global temperature anomalies and
NOAA Mauna Loa CO₂ data so the agent can put current weather into a
longer-term climate perspective.
"""

import json
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

DATASETS = {
    "berkeley_earth": {
        "url": (
            "https://berkeley-earth-temperature.s3.us-west-1.amazonaws.com/"
            "Global/Land_and_Ocean_complete.txt"
        ),
        "filename": "berkeley_earth_land_ocean.txt",
    },
    "mauna_loa_co2": {
        "url": "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv",
        "filename": "mauna_loa_co2.csv",
    },
}

BE_COLUMNS = [
    "Year", "Month",
    "Monthly Anomaly", "Monthly Unc",
    "Annual Anomaly", "Annual Unc",
    "Five-year Anomaly", "Five-year Unc",
    "Ten-year Anomaly", "Ten-year Unc",
    "Twenty-year Anomaly", "Twenty-year Unc",
]


class ClimateContext:
    """Provides historical temperature and CO₂ summaries."""

    def __init__(self):
        self._temp_df: pd.DataFrame | None = None
        self._co2_df: pd.DataFrame | None = None

    # --- data loading (cached after first call) ---

    @staticmethod
    def _download(name: str) -> Path:
        spec = DATASETS[name]
        dest = DATA_DIR / spec["filename"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            return dest
        resp = requests.get(spec["url"], stream=True, timeout=30)
        resp.raise_for_status()
        with dest.open("wb") as f:
            for chunk in resp.iter_content(8192):
                f.write(chunk)
        return dest

    def _load_temperature(self) -> pd.DataFrame:
        if self._temp_df is not None:
            return self._temp_df
        path = self._download("berkeley_earth")
        df = pd.read_csv(
            path, comment="%", sep=r"\s+",
            header=None, names=BE_COLUMNS, na_values=["NaN"],
        )
        df = df.drop_duplicates(subset=["Year", "Month"], keep="first").reset_index(drop=True)
        df["Year"] = df["Year"].astype(int)
        df["Month"] = df["Month"].astype(int)
        self._temp_df = df
        return df

    def _load_co2(self) -> pd.DataFrame:
        if self._co2_df is not None:
            return self._co2_df
        path = self._download("mauna_loa_co2")
        df = pd.read_csv(path, comment="#")
        # NOAA uses -99.99 as missing sentinel
        df.loc[df["average"] < 0, "average"] = pd.NA
        self._co2_df = df
        return df

    # --- public tool method ---

    def get_climate_context(self, month: int | None = None) -> str:
        """Return a summary of global temperature anomaly and CO₂ trends.

        If *month* is given (1-12), includes the historical average for that
        month so the agent can say whether current conditions are unusual.
        """
        try:
            temp = self._load_temperature()
            co2 = self._load_co2()

            # latest available temperature reading
            last_temp = temp.dropna(subset=["Monthly Anomaly"]).iloc[-1]

            # decade summaries for temperature
            temp_valid = temp.dropna(subset=["Monthly Anomaly"]).copy()
            temp_valid["Decade"] = (temp_valid["Year"] // 10) * 10
            decade_means = (
                temp_valid.groupby("Decade")["Monthly Anomaly"]
                .mean().round(3).tail(5)
                .to_dict()
            )
            # make keys JSON-friendly strings
            decade_means = {str(k): v for k, v in decade_means.items()}

            # latest CO₂ reading
            co2_valid = co2.dropna(subset=["average"])
            last_co2 = co2_valid.iloc[-1]

            result = {
                "temperature": {
                    "latest_year": int(last_temp["Year"]),
                    "latest_month": int(last_temp["Month"]),
                    "anomaly_c": round(float(last_temp["Monthly Anomaly"]), 3),
                    "reference_period": "Jan 1951 – Dec 1980 avg",
                    "decade_avg_anomalies": decade_means,
                },
                "co2_ppm": {
                    "latest_year": int(last_co2["year"]),
                    "latest_month": int(last_co2["month"]),
                    "average_ppm": round(float(last_co2["average"]), 2),
                },
                "note": (
                    "Temperature anomalies are from Berkeley Earth (land+ocean). "
                    "CO₂ is from NOAA Mauna Loa. Both are global indicators, not "
                    "local to any single city."
                ),
            }

            # optional: historical average for a specific month
            if month and 1 <= month <= 12:
                month_data = temp_valid[temp_valid["Month"] == month]
                recent = month_data[month_data["Year"] >= 2000]
                result["month_context"] = {
                    "month": month,
                    "all_time_avg_anomaly": round(float(month_data["Monthly Anomaly"].mean()), 3),
                    "post_2000_avg_anomaly": round(float(recent["Monthly Anomaly"].mean()), 3),
                }

            return json.dumps(result)
        except Exception as exc:
            return json.dumps({"error": str(exc)})
