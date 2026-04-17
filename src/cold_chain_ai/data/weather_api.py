from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote_plus
from urllib.request import urlopen

try:
    import streamlit as st
except ImportError:  # pragma: no cover
    class _StreamlitCacheFallback:
        @staticmethod
        def cache_data(ttl: int | None = None):  # type: ignore[override]
            def decorator(func):
                return func

            return decorator

    st = _StreamlitCacheFallback()  # type: ignore[assignment]


WMO_WEATHER_CODES: dict[int, str] = {code: "Unknown weather condition" for code in range(100)}
WMO_WEATHER_CODES.update(
    {
        0: "Clear sky",
        1: "Mainly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Depositing rime fog",
        51: "Light drizzle",
        53: "Moderate drizzle",
        55: "Dense drizzle",
        56: "Light freezing drizzle",
        57: "Dense freezing drizzle",
        61: "Slight rain",
        63: "Moderate rain",
        65: "Heavy rain",
        66: "Light freezing rain",
        67: "Heavy freezing rain",
        71: "Slight snow fall",
        73: "Moderate snow fall",
        75: "Heavy snow fall",
        77: "Snow grains",
        80: "Slight rain showers",
        81: "Moderate rain showers",
        82: "Violent rain showers",
        85: "Slight snow showers",
        86: "Heavy snow showers",
        95: "Thunderstorm",
        96: "Thunderstorm with slight hail",
        99: "Thunderstorm with heavy hail",
    }
)


class WeatherService:
    @staticmethod
    def _fallback_weather(city_name: str) -> dict[str, Any]:
        return {
            "city": city_name,
            "temperature_c": 0.0,
            "humidity_pct": 0.0,
            "wind_kmh": 0.0,
            "precipitation_mm": 0.0,
            "weather_code": 0,
            "weather_description": "Weather data unavailable",
            "weather_risk_score": 0.0,
            "forecast_precip_prob": 0.0,
            "lat": 0.0,
            "lon": 0.0,
            "country": "",
        }

    @staticmethod
    def _fetch_json(url: str) -> dict[str, Any]:
        with urlopen(url, timeout=15) as response:  # noqa: S310
            return json.loads(response.read().decode("utf-8"))

    @staticmethod
    def _compute_weather_risk(
        temperature_c: float,
        wind_kmh: float,
        precipitation_mm: float,
        weather_code: int,
    ) -> float:
        risk = 0.0
        if temperature_c > 30:
            risk += 0.3
        if temperature_c < -10:
            risk += 0.2
        if wind_kmh > 60:
            risk += 0.25
        if precipitation_mm > 5:
            risk += 0.25
        if weather_code in [71, 73, 75, 77, 85, 86]:
            risk += 0.3
        if weather_code in [95, 96, 99]:
            risk += 0.4
        return min(risk, 1.0)

    @staticmethod
    @st.cache_data(ttl=1800)
    def get_weather(city_name: str) -> dict[str, Any]:
        try:
            geocode_url = (
                "https://geocoding-api.open-meteo.com/v1/search"
                f"?name={quote_plus(city_name)}&count=1"
            )
            geocode_payload = WeatherService._fetch_json(geocode_url)
            results = geocode_payload.get("results", [])
            if not results:
                return WeatherService._fallback_weather(city_name)

            top_result = results[0]
            latitude = float(top_result.get("latitude", 0.0))
            longitude = float(top_result.get("longitude", 0.0))
            country = str(top_result.get("country", ""))
            resolved_city = str(top_result.get("name", city_name))

            forecast_url = (
                "https://api.open-meteo.com/v1/forecast"
                f"?latitude={latitude}&longitude={longitude}"
                "&current=temperature_2m,relative_humidity_2m,"
                "wind_speed_10m,precipitation,weather_code,apparent_temperature"
                "&hourly=temperature_2m,precipitation_probability"
                "&forecast_days=1"
            )
            forecast_payload = WeatherService._fetch_json(forecast_url)
            current = forecast_payload.get("current", {})
            hourly = forecast_payload.get("hourly", {})
            hourly_precip = hourly.get("precipitation_probability", []) or []
            forecast_precip_prob = float(max(hourly_precip[:6] or [0.0]))

            temperature_c = float(current.get("temperature_2m", 0.0))
            humidity_pct = float(current.get("relative_humidity_2m", 0.0))
            wind_kmh = float(current.get("wind_speed_10m", 0.0))
            precipitation_mm = float(current.get("precipitation", 0.0))
            weather_code = int(current.get("weather_code", 0))
            description = WMO_WEATHER_CODES.get(weather_code, "Unknown weather condition")
            risk_score = WeatherService._compute_weather_risk(
                temperature_c=temperature_c,
                wind_kmh=wind_kmh,
                precipitation_mm=precipitation_mm,
                weather_code=weather_code,
            )

            return {
                "city": resolved_city,
                "temperature_c": temperature_c,
                "humidity_pct": humidity_pct,
                "wind_kmh": wind_kmh,
                "precipitation_mm": precipitation_mm,
                "weather_code": weather_code,
                "weather_description": description,
                "weather_risk_score": risk_score,
                "forecast_precip_prob": forecast_precip_prob,
                "lat": latitude,
                "lon": longitude,
                "country": country,
            }
        except Exception:
            return WeatherService._fallback_weather(city_name)

    @staticmethod
    def get_city_from_route(route_id: str) -> tuple[str, str]:
        normalized = route_id.strip()
        if "->" in normalized:
            parts = [part.strip() for part in normalized.split("->", maxsplit=1)]
            return parts[0], parts[1]
        if "-" in normalized:
            parts = [part.strip() for part in normalized.split("-")]
            if len(parts) >= 2:
                origin = parts[0]
                destination = "-".join(parts[1:]).strip()
                return origin, destination
        return normalized, normalized

    @staticmethod
    def get_route_weather(origin: str, destination: str) -> dict[str, Any]:
        origin_weather = WeatherService.get_weather(origin)
        destination_weather = WeatherService.get_weather(destination)
        combined_risk = max(
            float(origin_weather.get("weather_risk_score", 0.0)),
            float(destination_weather.get("weather_risk_score", 0.0)),
        )

        risk_level = (
            "HIGH" if combined_risk >= 0.7 else "MODERATE" if combined_risk >= 0.4 else "LOW"
        )
        risk_notes = []
        if int(destination_weather.get("weather_code", 0)) in [95, 96, 99]:
            risk_notes.append(
                f"Thunderstorms at destination ({destination_weather.get('city', destination)})."
            )
        if float(origin_weather.get("precipitation_mm", 0.0)) > 5:
            risk_notes.append(
                f"High precipitation risk at origin ({origin_weather.get('city', origin)})."
            )
        if not risk_notes:
            risk_notes.append("No major weather disruptions detected.")
        risk_notes.append(f"Combined route weather risk: {risk_level}")

        return {
            "origin": origin_weather,
            "destination": destination_weather,
            "combined_risk": combined_risk,
            "risk_description": " ".join(risk_notes),
        }
