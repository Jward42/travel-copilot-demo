"""Planning workflow: retrieve one pool per destination → evaluate in code → explain and check.

Routing is fixed code. A model is called only by the explanation step, over
computed facts; prices, totals, and selections come from `domain.py`.
"""
import asyncio
import os
from typing import Any, TypedDict
from uuid import uuid4

import httpx
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from services.common.contracts import (
    ConfirmedTripRequest, PlanResult, ProviderUsage, ToolEnvelope, ToolTripQuery, WeatherContext, WeatherQuery,
    named_hotel, weather_not_configured,
)
from services.common.logging import event
from services.planner.app.date_windows import checked_windows
from services.planner.app.domain import (
    TripScope, build_plan, choose_date, date_option, evaluate_alternative, for_dates,
)
from services.planner.app.explain import Explainer, explain
from services.planner.app.messages import stopped_message
from services.planner.app.observability import record_explanation_fallback
from services.planner.app.trace import plan_summary, tracer


class PlanningStopped(RuntimeError):
    """A run that cannot produce a plan, with a message the traveler can act on."""

    def __init__(self, error_code: str, message: str):
        super().__init__(message)
        self.error_code = error_code
        self.message = message


class PlannerState(TypedDict, total=False):
    request: ConfirmedTripRequest
    trace_id: str
    execution_mode: str
    warnings: list[str]
    envelopes: dict[str, ToolEnvelope]
    # Flexible dates only: one (outbound, return, envelope, weather) entry per checked window.
    windows: list[tuple[Any, Any, ToolEnvelope, WeatherContext]]
    provider_usage: dict[str, Any]
    weather: dict[str, WeatherContext]
    result: PlanResult


def search_windows(request: ConfirmedTripRequest) -> list[tuple[Any, Any]]:
    """The (outbound, return) pairs this run searches: the fixed dates, or a bounded sample of a range."""
    if request.flexible_dates:
        return checked_windows(request.outbound_date, request.return_date, request.nights, request.weekend_only)
    return [(request.outbound_date, request.return_date)]


def build_tool_query(scope: TripScope, destination: str, request_id: str, trace_id: str, tool_call_id: str,
                     execution_mode: str = "fixture") -> ToolTripQuery:
    """One budget-free search for one destination.

    The query type has no budget field, so a budget cannot reach provider search
    arguments; every budget for this destination reuses this one pool.
    """
    return ToolTripQuery(
        schema_version=2, request_id=request_id, trace_id=trace_id, tool_call_id=tool_call_id,
        execution_mode=execution_mode, origin=scope.origin, destination=destination,
        outbound_date=scope.outbound_date, return_date=scope.return_date,
        adults=scope.adults, rooms=scope.rooms, currency=scope.currency,
        origin_airports=list(scope.airport_groups.get(scope.origin, [])),
        destination_airports=list(scope.airport_groups.get(destination, [])),
        stay_area=scope.stay_areas.get(destination),
        **dict(zip(("hotel_name", "hotel_match"), named_hotel(getattr(scope, "unsupported_items", [])) or ())),
    )


async def tool_headers() -> dict[str, str]:
    """On Cloud Run the Tool Service accepts only the Planner's identity: send a Google ID token for it."""
    audience = os.environ.get("TOOL_SERVICE_AUDIENCE")
    if not audience:
        return {}
    from google.auth.transport.requests import Request
    from google.oauth2.id_token import fetch_id_token

    token = await asyncio.to_thread(fetch_id_token, Request(), audience)
    return {"Authorization": f"Bearer {token}"}


async def _mcp_call(name: str, query: dict) -> dict:
    url = os.environ.get("MCP_URL", "http://127.0.0.1:8001/mcp")
    async with httpx.AsyncClient(headers=await tool_headers(), timeout=httpx.Timeout(60, read=120)) as http:
        async with streamable_http_client(url, http_client=http) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                response = await session.call_tool(name, {"query": query})
    if response.isError or response.structuredContent is None:
        raise RuntimeError("MCP tool call failed or returned no structured content")
    return response.structuredContent


async def call_tool(query: ToolTripQuery) -> ToolEnvelope:
    return ToolEnvelope.model_validate(await _mcp_call("search_trip_candidates", query.model_dump(mode="json")))


async def call_weather(query: WeatherQuery) -> WeatherContext:
    return WeatherContext.model_validate(await _mcp_call("get_weather_context", query.model_dump(mode="json")))


def build_planning_graph(explainer: Explainer | None = None, tool=call_tool, weather=None):
    async def retrieve(state: PlannerState) -> PlannerState:
        request, trace_id, mode = state["request"], state["trace_id"], state["execution_mode"]
        windows = search_windows(request)
        queries = [build_tool_query(for_dates(request, outbound, returning), destination, request.request_id,
                                    trace_id, str(uuid4()), mode)
                   for destination in request.destinations for outbound, returning in windows]
        for query in queries:
            event("planner", "retrieve", request.request_id, trace_id, tool_call="search_trip_candidates",
                  tool_call_id=query.tool_call_id, destination=query.destination, execution_mode=mode)
        async def one(query: ToolTripQuery) -> ToolEnvelope:
            usage = ProviderUsage()
            for attempt in range(2):
                title = f"Search flights and stays for {query.destination}" + (" (retry)" if attempt else "")
                async with tracer().step("retrieve", f"search_{query.destination}", "api", title, {
                        "origin": query.origin, "destination": query.destination, "attempt": attempt + 1,
                        "dates": f"{query.outbound_date} to {query.return_date}", "source": mode}) as step:
                    try:
                        envelope = await tool(query)
                    except Exception as exc:
                        step.status, step.output = ("error" if attempt else "retry"), {"error": type(exc).__name__}
                        if attempt:
                            event("planner", "retrieve_error", request.request_id, trace_id,
                                  destination=query.destination, error_type=type(exc).__name__)
                            return ToolEnvelope(schema_version=2, status="error", execution_mode=mode, payload=None,
                                                evidence_refs=[], warnings=["The source could not be reached."],
                                                usage=usage, error_code="PROVIDER_ERROR")
                        continue
                    usage.provider_calls += envelope.usage.provider_calls
                    usage.cache_hits += envelope.usage.cache_hits
                    usage.estimated_cost_usd += envelope.usage.estimated_cost_usd
                    pool = envelope.payload
                    step.output = {"status": envelope.status, "error_code": envelope.error_code,
                                   "flights": len(pool.flights) if pool else 0,
                                   "stays": len(pool.lodging) if pool else 0, "cache_hits": envelope.usage.cache_hits}
                    if envelope.status == "error" and envelope.error_code == "PROVIDER_ERROR" and not attempt:
                        step.status = "retry"
                        continue
                    step.check("flights_and_stays_returned", bool(pool and pool.flights and pool.lodging),
                               envelope.error_code or "")
                    if envelope.status == "error":
                        step.status = "error"
                    warnings = [*envelope.warnings, "The source recovered after one retry."] if attempt \
                        and envelope.status != "error" else envelope.warnings
                    return envelope.model_copy(update={"usage": usage, "warnings": warnings})
            raise AssertionError("bounded retry must return or fail")

        async def forecast(query: ToolTripQuery) -> WeatherContext:
            """Weather is enriching: any failure here becomes a labeled omission, never a stopped run."""
            if weather is None:
                return weather_not_configured()
            try:
                return WeatherContext.model_validate(await weather(WeatherQuery(
                    schema_version=2, request_id=query.request_id, trace_id=trace_id, tool_call_id=str(uuid4()),
                    execution_mode=mode, destination=query.destination, outbound_date=query.outbound_date,
                    return_date=query.return_date)))
            except Exception as exc:
                event("planner", "weather_omitted", request.request_id, trace_id, destination=query.destination,
                      error_type=type(exc).__name__)
                return WeatherContext(status="unavailable", reason_code="WEATHER_SOURCE_FAILED")

        envelopes, forecasts = await asyncio.gather(asyncio.gather(*(one(query) for query in queries)),
                                                    asyncio.gather(*(forecast(query) for query in queries)))
        for query, envelope in zip(queries, envelopes):
            if envelope.execution_mode != mode:
                raise RuntimeError("tool returned a different execution mode than requested")
        if all(envelope.payload is None or not (envelope.payload.flights or envelope.payload.lodging)
               for envelope in envelopes):
            code = "LIVE_LIMIT_REACHED" if any(item.error_code == "PROVIDER_LIMIT_REACHED" for item in envelopes) \
                else "REQUIRED_EVIDENCE_MISSING"
            # The code goes to logs and the stored outcome; the traveler reads one plain cause and a next step.
            raise PlanningStopped(code, stopped_message(request, envelopes))
        usage = {
            "provider_calls": sum(item.usage.provider_calls for item in envelopes),
            "cache_hits": sum(item.usage.cache_hits for item in envelopes),
            "estimated_provider_cost_usd": str(sum(item.usage.estimated_cost_usd for item in envelopes)),
        }
        event("planner", "provider_usage", request.request_id, trace_id, execution_mode=mode, **usage)
        event("planner", "weather", request.request_id, trace_id, contexts=[
            {"destination": query.destination, "status": item.status, "reason_code": item.reason_code,
             "provider": item.provider} for query, item in zip(queries, forecasts)])
        warnings = [*state.get("warnings", []), *{warning for item in envelopes for warning in item.warnings}]
        if request.flexible_dates:
            event("planner", "date_windows", request.request_id, trace_id, checked=len(windows),
                  dates=[outbound.isoformat() for outbound, _ in windows])
            return {"windows": [(query.outbound_date, query.return_date, envelope, forecast)
                                for query, envelope, forecast in zip(queries, envelopes, forecasts)],
                    "provider_usage": usage, "warnings": warnings}
        return {"envelopes": dict(zip(request.destinations, envelopes)), "provider_usage": usage,
                "weather": dict(zip(request.destinations, forecasts)),
                "warnings": [*state.get("warnings", []),
                             *{warning for item in envelopes for warning in item.warnings}]}

    def calculate(state: PlannerState) -> PlannerState:
        request = state["request"]
        if request.flexible_dates:
            return calculate_dates(state)
        alternatives = [evaluate_alternative(request, destination, state["envelopes"][destination])
                        for destination in request.destinations]
        result = build_plan(request, state["trace_id"], str(uuid4()), alternatives,
                            state.get("warnings", []), state["weather"])
        event("planner", "evaluate", result.request_id, result.trace_id, alternatives=[
            {"destination": item.destination, "pool": item.candidate_pool_id,
             "budgets": [budget.status for budget in item.budget_results],
             "cost_discovery": item.cost_discovery.status if item.cost_discovery else None}
            for item in alternatives])
        return {"result": result}

    def calculate_dates(state: PlannerState) -> PlannerState:
        """Price every checked window, choose the lowest complete total, and plan those exact dates."""
        request, destination = state["request"], state["request"].destinations[0]
        windows = state["windows"]
        options = [date_option(request, destination, outbound, returning, envelope)
                   for outbound, returning, envelope, _ in windows]
        chosen = choose_date(options)
        options = [item.model_copy(update={"chosen": index == chosen}) for index, item in enumerate(options)]
        outbound, returning, envelope, forecast = windows[chosen]
        alternative = evaluate_alternative(for_dates(request, outbound, returning), destination, envelope)
        result = build_plan(request, state["trace_id"], str(uuid4()), [alternative], state.get("warnings", []),
                            {destination: forecast}, date_options=options)
        event("planner", "evaluate", result.request_id, result.trace_id, chosen_outbound=outbound.isoformat(),
              dates=[{"outbound": item.outbound_date.isoformat(), "status": item.status,
                      "lowest_total": str(item.lowest_total.amount) if item.lowest_total else None}
                     for item in options])
        return {"result": result}

    async def compose(state: PlannerState, config: RunnableConfig) -> PlannerState:
        result = state["result"]

        def log(node: str, fields: dict) -> None:
            event("planner", node, result.request_id, result.trace_id, **fields)

        explanation = await explain(result, explainer, config=config, on_event=log)
        if explanation.source == "template":
            await record_explanation_fallback(config, explanation.attempts, len(explanation.violations))
        return {"result": result.model_copy(update={"explanation": explanation})}

    builder = StateGraph(PlannerState)
    builder.add_node("retrieve", retrieve)
    async def calculate_traced(state: PlannerState) -> PlannerState:
        async with tracer().step("rank", "total_and_rank", "code",
                                 "Add totals, label estimates, apply budgets, and rank in code") as step:
            update = calculate(state)
            plan_summary(step, update["result"])
            return update

    builder.add_node("calculate", calculate_traced)
    builder.add_node("compose", compose)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "calculate")
    builder.add_edge("calculate", "compose")
    builder.add_edge("compose", END)
    return builder.compile()
