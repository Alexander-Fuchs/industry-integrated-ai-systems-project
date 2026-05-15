"""Fetch the latest Area Forecast Discussion - adapted from Project 5 domain work.

Project 5 trained a language model on AFDs from WFO Norman (OUN).  Here we
fetch the *real* latest AFD from any WFO via the NWS API so the agent can
explain the forecaster's reasoning behind the numbers.
"""

import json
import requests

NWS_BASE = "https://api.weather.gov"
NWS_HEADERS = {
    "User-Agent": "(WeatherIntelligenceAgent, student-project)",
    "Accept": "application/geo+json",
}
TIMEOUT = 10

# Sections that are most useful for a general weather briefing.
# We skip aviation and the point-temperature table to save context tokens.
_SKIP_SECTIONS = {".AVIATION", ".PRELIMINARY POINT TEMPS/POPS"}


class ForecastDiscussion:
    """Fetches the latest AFD from a NWS Weather Forecast Office."""

    @staticmethod
    def _trim_afd(text: str, max_chars: int = 3000) -> str:
        """Remove boilerplate headers and low-value sections, then truncate."""
        lines = text.split("\n")

        keep, skip = [], False
        for line in lines:
            upper = line.strip().upper()

            # toggle skip when we hit a section header we want to exclude
            if any(upper.startswith(s) for s in _SKIP_SECTIONS):
                skip = True
            elif upper.startswith(".") and not skip:
                skip = False
            elif upper == "&&":
                skip = False
                continue

            if not skip:
                keep.append(line)

        trimmed = "\n".join(keep).strip()

        # drop the WMO header block (first few lines before the discussion)
        if "Area Forecast Discussion" in trimmed:
            idx = trimmed.index("Area Forecast Discussion")
            trimmed = trimmed[idx:]

        if len(trimmed) > max_chars:
            trimmed = trimmed[:max_chars] + "\n[... truncated]"

        return trimmed

    def get_forecast_discussion(self, office: str) -> str:
        """Return the latest AFD text for a WFO (e.g. 'OUN', 'MFL')."""
        try:
            url = f"{NWS_BASE}/products/types/AFD/locations/{office.upper()}"
            resp = requests.get(url, headers=NWS_HEADERS, timeout=TIMEOUT)
            resp.raise_for_status()
            products = resp.json().get("@graph", [])

            if not products:
                return json.dumps({"error": f"No AFD products found for office {office}"})

            latest_id = products[0]["id"]
            detail = requests.get(
                f"{NWS_BASE}/products/{latest_id}",
                headers=NWS_HEADERS,
                timeout=TIMEOUT,
            )
            detail.raise_for_status()
            raw_text = detail.json().get("productText", "")

            return json.dumps({
                "office": office.upper(),
                "issued": products[0].get("issuanceTime", "unknown"),
                "discussion": self._trim_afd(raw_text),
            })
        except Exception as exc:
            return json.dumps({"error": str(exc)})
