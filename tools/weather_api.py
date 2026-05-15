"""NWS weather data tools - adapted from Project 6.

Wraps the National Weather Service API for geocoding, alerts, forecasts,
and current observations. All endpoints are free and need no API key.
"""

import json
import requests

NWS_BASE = "https://api.weather.gov"
NWS_HEADERS = {
    "User-Agent": "(WeatherIntelligenceAgent, student-project)",
    "Accept": "application/geo+json",
}
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
TIMEOUT = 10


class WeatherAPI:
    """Stateless helper that turns city/state into NWS weather data."""

    # --- internal helpers ---

    @staticmethod
    def _nws_get(url: str) -> dict:
        resp = requests.get(url, headers=NWS_HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
        return resp.json()

    @staticmethod
    def _nws_value(obj: dict | None):
        if obj is None:
            return None
        return obj.get("value")

    @staticmethod
    def _safe(func):
        """Decorator: convert any exception into a JSON error string."""
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                return json.dumps({"error": str(exc)})
        wrapper.__name__ = func.__name__
        return wrapper

    # --- public tool methods ---

    def geocode_location(self, city: str, state: str) -> str:
        """Resolve a US city/state to lat/lon and NWS grid metadata."""
        try:
            resp = requests.get(
                GEOCODE_URL,
                params={"name": city, "count": 5, "language": "en", "format": "json"},
                timeout=TIMEOUT,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])

            match = None
            for r in results:
                if r.get("country_code") == "US" and state.upper() in (
                    r.get("admin1", "").upper(),
                    r.get("admin1_code", "").upper(),
                ):
                    match = r
                    break
            if match is None and results:
                match = results[0]
            if match is None:
                return json.dumps({"error": f"Could not geocode {city}, {state}"})

            lat = round(match["latitude"], 4)
            lon = round(match["longitude"], 4)
            props = self._nws_get(f"{NWS_BASE}/points/{lat},{lon}")["properties"]

            return json.dumps({
                "city": city,
                "state": state,
                "latitude": lat,
                "longitude": lon,
                "grid_office": props["gridId"],
                "grid_x": props["gridX"],
                "grid_y": props["gridY"],
                "forecast_url": props["forecast"],
                "stations_url": props["observationStations"],
            })
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    def get_alerts(self, state: str) -> str:
        """Fetch active NWS alerts for a US state (two-letter code)."""
        try:
            data = self._nws_get(f"{NWS_BASE}/alerts/active?area={state.upper()}")
            features = data.get("features", [])

            if not features:
                return json.dumps({"state": state, "alert_count": 0, "alerts": []})

            alerts = []
            for f in features[:5]:
                p = f["properties"]
                alerts.append({
                    "event": p.get("event"),
                    "headline": p.get("headline"),
                    "severity": p.get("severity"),
                    "description": (p.get("description") or "")[:500],
                })
            return json.dumps({"state": state, "alert_count": len(features), "alerts": alerts})
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    def get_forecast(self, forecast_url: str) -> str:
        """Fetch the 7-day forecast from a NWS forecast URL."""
        try:
            periods = self._nws_get(forecast_url)["properties"]["periods"]

            short = []
            for p in periods[:6]:
                short.append({
                    "name": p["name"],
                    "temperature": p["temperature"],
                    "temperatureUnit": p["temperatureUnit"],
                    "windSpeed": p["windSpeed"],
                    "windDirection": p["windDirection"],
                    "shortForecast": p["shortForecast"],
                    "detailedForecast": p["detailedForecast"][:300],
                })
            return json.dumps({"periods": short})
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    def get_observations(self, stations_url: str) -> str:
        """Fetch latest observation from the nearest NWS station."""
        try:
            stations = self._nws_get(stations_url)["features"]
            if not stations:
                return json.dumps({"error": "No stations found"})

            station_id = stations[0]["properties"]["stationIdentifier"]
            obs = self._nws_get(
                f"{NWS_BASE}/stations/{station_id}/observations/latest"
            )["properties"]

            return json.dumps({
                "station": station_id,
                "timestamp": obs.get("timestamp"),
                "temperature_c": self._nws_value(obs.get("temperature")),
                "humidity_pct": self._nws_value(obs.get("relativeHumidity")),
                "wind_speed_kmh": self._nws_value(obs.get("windSpeed")),
                "wind_direction_deg": self._nws_value(obs.get("windDirection")),
                "description": obs.get("textDescription"),
            })
        except Exception as exc:
            return json.dumps({"error": str(exc)})
