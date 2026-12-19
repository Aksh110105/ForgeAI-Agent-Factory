"""Keyless public HTTP API tool using Open-Meteo for current weather conditions."""

from __future__ import annotations

from typing import Any, Dict, Optional

import httpx

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def get_weather(
    location: Optional[str] = None,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    timeout: float = 8.0,
) -> Dict[str, Any]:
    """Fetch current weather from Open-Meteo (no API key required)."""
    try:
        with httpx.Client(timeout=timeout) as client:
            resolved_name = location or f"{latitude},{longitude}"
            if latitude is None or longitude is None:
                if not location:
                    return {"error": "Provide either a location name or latitude/longitude."}
                geo = client.get(GEOCODE_URL, params={"name": location, "count": 1})
                geo.raise_for_status()
                results = geo.json().get("results") or []
                if not results:
                    return {"error": f"Location not found: {location}"}
                latitude = float(results[0]["latitude"])
                longitude = float(results[0]["longitude"])
                resolved_name = f"{results[0].get('name')}, {results[0].get('country', '')}".strip(", ")

            resp = client.get(
                FORECAST_URL,
                params={
                    "latitude": latitude,
                    "longitude": longitude,
                    "current": "temperature_2m,wind_speed_10m,weather_code",
                },
            )
            resp.raise_for_status()
            data = resp.json()
            current = data.get("current", {})
            return {
                "location": resolved_name,
                "latitude": latitude,
                "longitude": longitude,
                "temperature_c": current.get("temperature_2m"),
                "wind_speed_kmh": current.get("wind_speed_10m"),
                "weather_code": current.get("weather_code"),
                "source": "open-meteo.com",
            }
    except Exception as exc:
        return {"error": f"Weather API unavailable: {exc}", "location": location}
