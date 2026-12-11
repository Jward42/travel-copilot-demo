import os
from typing import Any

from mcp.server.fastmcp import FastMCP
from redis.asyncio import Redis

from services.common.contracts import GROUP_TRAVEL_MESSAGE, MAX_TRAVELERS, ToolEnvelope, ToolTripQuery, WeatherQuery
from services.common.env import load_env
from services.common.logging import configure_logging, event
from services.common.spend import SpendGuard
from services.tools.app.retrieval import LiveRetriever, fixture_envelope
from services.tools.app.weather import WeatherService


configure_logging()
load_env()
fixture_case = os.environ.get("FIXTURE_CASE", "complete")
if fixture_case not in ("complete", "incomplete_fees", "full_scenario"):
    raise ValueError("FIXTURE_CASE must be complete, incomplete_fees, or full_scenario")

mcp = FastMCP("tool-service", host=os.environ.get("MCP_HOST", "127.0.0.1"),
              port=8001, stateless_http=True, json_response=True)
_live: LiveRetriever | None = None
_weather: WeatherService | None = None
_redis: Redis | None = None


def redis() -> Redis:
    global _redis
    if _redis is None:
        _redis = Redis.from_url(os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0"))
    return _redis


def live() -> LiveRetriever:
    global _live
    if _live is None:
        _live = LiveRetriever(redis(), SpendGuard(redis()),
                              os.environ.get("SERPAPI_API_KEY") or os.environ.get("serp_api_token"))
    return _live


def weather() -> WeatherService:
    global _weather
    if _weather is None:
        _weather = WeatherService(redis(), openweather_key=os.environ.get("OPENWEATHER_API_KEY") or None)
    return _weather


@mcp.tool()
async def search_trip_candidates(query: dict[str, Any]) -> dict[str, Any]:
    """Return typed flight and lodging candidates for one destination; budgets are never accepted."""
    if isinstance(query.get("adults"), int) and query["adults"] > MAX_TRAVELERS:
        mode = query.get("execution_mode")
        return ToolEnvelope(schema_version=2, status="error", execution_mode=mode if mode in ("live", "fixture")
                            else "fixture", payload=None, evidence_refs=[], warnings=[GROUP_TRAVEL_MESSAGE],
                            error_code="PARTY_UNSUPPORTED").model_dump(mode="json")
    typed_query = ToolTripQuery.model_validate(query)
    if typed_query.execution_mode == "live":
        envelope = await live().retrieve(typed_query)
    else:
        envelope = fixture_envelope(typed_query, fixture_case)
    event("tool-service", "candidates", typed_query.request_id, typed_query.trace_id,
          tool_call="search_trip_candidates", tool_call_id=typed_query.tool_call_id,
          destination=typed_query.destination, execution_mode=envelope.execution_mode, status=envelope.status,
          error_code=envelope.error_code, provider_calls=envelope.usage.provider_calls,
          cache_hits=envelope.usage.cache_hits)
    return envelope.model_dump(mode="json")


@mcp.tool()
async def get_weather_context(query: dict[str, Any]) -> dict[str, Any]:
    """Return typed forecast context for one destination's trip dates; it never affects money."""
    typed_query = WeatherQuery.model_validate(query)
    context, usage = await weather().context(typed_query)
    event("tool-service", "weather", typed_query.request_id, typed_query.trace_id,
          tool_call="get_weather_context", tool_call_id=typed_query.tool_call_id,
          destination=typed_query.destination, execution_mode=typed_query.execution_mode, status=context.status,
          reason_code=context.reason_code, provider=context.provider, **usage)
    return context.model_dump(mode="json")


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
