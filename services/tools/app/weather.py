"""Weather context for one destination over the trip dates.

Open-Meteo is the primary source and OpenWeather's five-day forecast is the
fallback when its key is set. Only dates and numbers cross the boundary: the
summary is written here in code, never taken from provider text. Weather is
enriching, so every failure returns an `unavailable` context with a reason and
never blocks the comparison. Outside Live mode no provider is called: a fixed sample
forecast is returned, the same for every request, so the result page always has weather.
"""
import json
import os
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

import httpx
from redis.asyncio import Redis

from services.common.contracts import EvidenceRef, WeatherContext, WeatherDay, WeatherQuery, WeatherReason
from services.common.freshness import freshness_seconds, is_stale

OPEN_METEO = "Open-Meteo"
OPENWEATHER = "OpenWeather"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5/forecast"
SANITIZER_VERSION = "weather-numeric-v1"
FORECAST_DAYS = 16  # Open-Meteo's longest forecast; later trip dates are labeled, not guessed.
RAIN_LIKELY_PCT = 50
MIN_SLOTS_PER_DAY = 4  # OpenWeather reports 3-hour slots; fewer than 12 hours is not a day's high and low.

# Airport coordinates (two decimals, about 1 km): enough to pick a forecast grid cell.
COORDINATES = {
    "ATL": (33.64, -84.43), "AUS": (30.19, -97.67), "BNA": (36.12, -86.68), "BOS": (42.36, -71.01),
    "BWI": (39.18, -76.67), "CHS": (32.90, -80.04), "CLT": (35.21, -80.94), "DCA": (38.85, -77.04),
    "DEN": (39.86, -104.67), "DFW": (32.90, -97.04), "DTW": (42.21, -83.35), "EWR": (40.69, -74.17),
    "FLL": (26.07, -80.15), "HNL": (21.32, -157.92), "IAD": (38.95, -77.46), "IAH": (29.98, -95.34),
    "JFK": (40.64, -73.78), "LAS": (36.08, -115.15), "LAX": (33.94, -118.41), "LGA": (40.78, -73.87),
    "MCO": (28.43, -81.31), "MIA": (25.80, -80.29), "MSP": (44.88, -93.22), "MSY": (29.99, -90.26),
    "OAK": (37.72, -122.22), "ORD": (41.98, -87.90), "PDX": (45.59, -122.60), "PHL": (39.87, -75.24),
    "PHX": (33.43, -112.01), "PSP": (33.83, -116.51), "SAN": (32.73, -117.19), "SAT": (29.53, -98.47),
    "SEA": (47.45, -122.31), "SFO": (37.62, -122.38), "SJC": (37.36, -121.93), "SLC": (40.79, -111.98),
    "SMF": (38.70, -121.59), "SNA": (33.68, -117.87), "STL": (38.75, -90.37), "TPA": (27.98, -82.53),
    "YVR": (49.19, -123.18), "LHR": (51.47, -0.45), "CDG": (49.01, 2.55), "NRT": (35.77, 140.39),
    "HND": (35.55, 139.78), "MEX": (19.44, -99.07), "CUN": (21.04, -86.87),
}


class WeatherSourceError(RuntimeError):
    pass


def unavailable(reason: WeatherReason) -> WeatherContext:
    return WeatherContext(status="unavailable", reason_code=reason)


def trip_dates(query: WeatherQuery) -> list[date]:
    return [query.outbound_date + timedelta(days=offset)
            for offset in range((query.return_date - query.outbound_date).days + 1)]


SAMPLE_PROVIDER = "Sample forecast"
SAMPLE_CAPTURED_AT = datetime(2026, 12, 9, 18, 0, tzinfo=timezone.utc)
# Mild late-spring days, repeated over the trip: (high °C, low °C, chance of rain %).
SAMPLE_DAYS = [(17, 9, 10), (19, 10, 20), (18, 11, 60), (16, 9, 30), (18, 10, 10), (20, 11, 10), (17, 10, 40)]


def sample_context(query: WeatherQuery) -> WeatherContext:
    """The sample forecast used outside Live mode: synthetic, labeled as such in its evidence."""
    days = [WeatherDay(date=day, high_c=high, low_c=low, precipitation_probability_pct=rain)
            for day, (high, low, rain) in zip(trip_dates(query), SAMPLE_DAYS * (len(trip_dates(query)) // 7 + 1))]
    return WeatherContext(
        status="available", summary=summarize(days, []), provider=SAMPLE_PROVIDER, days=days,
        evidence_ref=EvidenceRef(
            evidence_id=f"weather:sample:{query.destination}", origin="synthetic", provider=SAMPLE_PROVIDER,
            captured_at=SAMPLE_CAPTURED_AT, sanitizer_version=SANITIZER_VERSION,
            sanitized_payload_key=f"sample-forecast:{query.destination}"))


def beyond_forecast(query: WeatherQuery, today: date) -> bool:
    # One extra day of slack: the destination's local date can run ahead of UTC.
    return query.outbound_date > today + timedelta(days=FORECAST_DAYS) or query.return_date < today


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if -90 <= value <= 70 else None  # outside Earth's recorded range: not trusted


def _probability(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 100:
        return None
    return round(value)


def parse_open_meteo(payload: dict) -> list[WeatherDay]:
    daily = payload.get("daily") or {}
    columns = [daily.get(key) or [] for key in
               ("time", "temperature_2m_max", "temperature_2m_min", "precipitation_probability_max")]
    days = []
    for raw_date, high, low, rain in zip(*columns[:3], columns[3] or [None] * len(columns[0])):
        high_c, low_c = _number(high), _number(low)
        try:
            day = date.fromisoformat(str(raw_date))
        except ValueError:
            continue
        if high_c is not None and low_c is not None and low_c <= high_c:
            days.append(WeatherDay(date=day, high_c=high_c, low_c=low_c,
                                   precipitation_probability_pct=_probability(rain)))
    return days


def parse_openweather(payload: dict) -> list[WeatherDay]:
    """Fold 3-hour slots into local calendar days; a day needs enough slots to have a high and a low."""
    offset = (payload.get("city") or {}).get("timezone")
    offset = offset if isinstance(offset, int) and abs(offset) <= 14 * 3600 else 0
    slots: dict[date, list[tuple[float, float, int | None]]] = defaultdict(list)
    for item in payload.get("list") or []:
        main = item.get("main") or {}
        high, low, stamp = _number(main.get("temp_max")), _number(main.get("temp_min")), item.get("dt")
        if high is None or low is None or not isinstance(stamp, int):
            continue
        pop = item.get("pop")
        rain = _probability(pop * 100) if isinstance(pop, (int, float)) and not isinstance(pop, bool) else None
        slots[datetime.fromtimestamp(stamp + offset, timezone.utc).date()].append((high, low, rain))
    days = []
    for day, values in sorted(slots.items()):
        if len(values) < MIN_SLOTS_PER_DAY:
            continue
        rains = [rain for _, _, rain in values if rain is not None]
        days.append(WeatherDay(date=day, high_c=max(high for high, _, _ in values),
                               low_c=min(low for _, low, _ in values),
                               precipitation_probability_pct=max(rains) if rains else None))
    return days


def _f(celsius: float) -> int:
    return round(celsius * 9 / 5 + 32)


def _span(values: list[int], unit: str) -> str:
    low, high = min(values), max(values)
    return f"{low}{unit}" if low == high else f"{low}–{high}{unit}"


def _day(value: date) -> str:
    return f"{value:%b} {value.day}"


def summarize(days: list[WeatherDay], missing: list[date]) -> str:
    """A short factual line built only from the typed numbers."""
    text = (f"Highs {_span([_f(d.high_c) for d in days], '°F')} ({_span([round(d.high_c) for d in days], '°C')}), "
            f"lows {_span([_f(d.low_c) for d in days], '°F')} ({_span([round(d.low_c) for d in days], '°C')})")
    known = [d for d in days if d.precipitation_probability_pct is not None]
    if known:
        wet = sum(d.precipitation_probability_pct >= RAIN_LIKELY_PCT for d in known)
        text += (f"; rain likely ({RAIN_LIKELY_PCT}%+ chance) on {wet} of {len(known)} days" if wet
                 else "; rain unlikely on every forecast day")
    text += f" ({_day(days[0].date)}–{_day(days[-1].date)})." if len(days) > 1 else f" ({_day(days[0].date)})."
    if missing:
        text += (f" The forecast does not reach {_day(missing[0])}" +
                 (f"–{_day(missing[-1])}" if len(missing) > 1 else "") + " yet.")
    return text


def to_context(forecast: list[WeatherDay], query: WeatherQuery, provider: str, captured_at: datetime,
               payload_key: str) -> WeatherContext:
    wanted = trip_dates(query)
    by_date = {day.date: day for day in forecast}
    days = [by_date[item] for item in wanted if item in by_date]
    if not days:
        return unavailable("WEATHER_OUTSIDE_FORECAST")
    missing = [item for item in wanted if item not in by_date]
    return WeatherContext(
        status="available", summary=summarize(days, missing), provider=provider, days=days, missing_dates=missing,
        evidence_ref=EvidenceRef(
            evidence_id=f"weather:{payload_key}:{captured_at.isoformat()}", origin="provider", provider=provider,
            captured_at=captured_at, sanitizer_version=SANITIZER_VERSION,
            sanitized_payload_key=f"{payload_key}#daily[{_day(days[0].date)}..{_day(days[-1].date)}]"))


class WeatherService:
    def __init__(self, redis: Redis | None, http: httpx.AsyncClient | None = None,
                 openweather_key: str | None = None):
        self.redis = redis
        self.http = http or httpx.AsyncClient(timeout=10)
        self.openweather_key = openweather_key

    async def _fetch(self, provider: str, airport: str) -> list[WeatherDay]:
        latitude, longitude = COORDINATES[airport]
        if provider == OPEN_METEO:
            response = await self.http.get(OPEN_METEO_URL, params={
                "latitude": latitude, "longitude": longitude, "timezone": "auto", "forecast_days": FORECAST_DAYS,
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max"})
            parse = parse_open_meteo
        else:
            response = await self.http.get(OPENWEATHER_URL, params={
                "lat": latitude, "lon": longitude, "units": "metric", "appid": self.openweather_key})
            parse = parse_openweather
        if response.status_code != 200:
            raise WeatherSourceError(f"{provider} returned HTTP {response.status_code}")
        days = parse(response.json())
        if not days:
            raise WeatherSourceError(f"{provider} returned no usable forecast days")
        return days

    async def _forecast(self, provider: str, airport: str, usage: dict) -> tuple[list[WeatherDay], datetime]:
        """A cached forecast for this location while it is fresh, else one provider call.

        The key is the location only: one 16-day forecast serves every trip date to it, and a
        different destination is a different key. Losing the cache costs a call, never correctness.
        """
        key = f"weather:v1:{provider.lower()}:{airport}"
        try:
            cached = await self.redis.get(key) if self.redis else None
            if cached:
                record = json.loads(cached)
                captured = datetime.fromisoformat(record["captured_at"])
                if not is_stale(captured, evidence_class="weather"):
                    usage["cache_hits"] += 1
                    return [WeatherDay.model_validate(day) for day in record["days"]], captured
        except Exception:
            pass
        usage["provider_calls"] += 1
        days = await self._fetch(provider, airport)
        captured = datetime.now(timezone.utc)
        try:
            if self.redis:
                await self.redis.set(key, json.dumps({"captured_at": captured.isoformat(), "days": [
                    day.model_dump(mode="json") for day in days]}), ex=freshness_seconds("weather"))
        except Exception:
            pass
        return days, captured

    async def context(self, query: WeatherQuery, today: date | None = None) -> tuple[WeatherContext, dict]:
        """The context and this call's usage; at most one call per source, no retry (it is free but bounded)."""
        usage = {"provider_calls": 0, "cache_hits": 0, "failed_sources": []}
        if query.execution_mode != "live":
            return sample_context(query), usage
        if beyond_forecast(query, today or datetime.now(timezone.utc).date()):
            return unavailable("WEATHER_OUTSIDE_FORECAST"), usage
        if query.destination not in COORDINATES:
            return unavailable("WEATHER_LOCATION_UNKNOWN"), usage
        for provider in [OPEN_METEO, *([OPENWEATHER] if self.openweather_key else [])]:
            try:
                days, captured = await self._forecast(provider, query.destination, usage)
            except Exception as exc:
                usage["failed_sources"].append(f"{provider}:{type(exc).__name__}")
                continue
            key = f"weather:v1:{provider.lower()}:{query.destination}"
            return to_context(days, query, provider, captured, key), usage
        return unavailable("WEATHER_SOURCE_FAILED"), usage
