"""The Planner as an MCP server: an MCP client plans a trip through the same API steps as the web page.

The client is the `mcp` library's own session, connected in memory to the server; the server calls
the Planner app in-process. The full flow needs PostgreSQL and Redis (TEST_DATABASE_URL and
TEST_REDIS_URL); the tool listing and confirmation rules run without them.
"""
import asyncio
import json

import httpx
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from services.planner.app import api
from services.planner.app.intake import ExtractionResult
from services.planner.app.intake_graph import IntakeService
from services.planner.app.model_port import ExtractionCall
from services.planner.app.observability import CLIENT_CHANNEL, tracing_config
from services.planner_mcp.server import PlannerClient, build_server
from tests.test_conversation_api import RecordingRunner
from tests.test_durable_state import DATABASE_URL, REDIS_URL, FixtureGraph, Planner

TRIP = ExtractionResult(origin="SFO", destinations=["SEA"], outbound_date="2027-04-12", return_date="2027-04-16",
                        adults=2, rooms=1, budgets=["1800"])


def stub_extract(*results: ExtractionResult):
    queue = list(results)

    async def extract(**_):
        return ExtractionCall(result=queue.pop(0) if len(queue) > 1 else queue[0], model="stub",
                              prompt_version="test", input_tokens=1, output_tokens=1, latency_ms=0)
    return extract


def mcp_server(live_token: str | None = None):
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://planner")
    return build_server(PlannerClient(http, live_token=live_token or ""))


def structured(result) -> dict:
    assert not result.isError, result.content
    return result.structuredContent


def test_the_tools_mirror_the_web_flow_and_say_when_searches_start():
    async def scenario():
        async with create_connected_server_and_client_session(mcp_server()._mcp_server) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert set(tools) == {"start_trip", "answer_trip", "choose_destinations", "confirm_trip", "check_trip",
                              "get_plan"}
        assert all(tool.outputSchema for tool in tools.values())  # typed by the shared contracts
        assert "Nothing is searched yet" in tools["start_trip"].description
        assert "explicitly agreed" in tools["confirm_trip"].description

    asyncio.run(scenario())


def test_nothing_is_planned_until_confirm_and_live_needs_a_local_token():
    api._intake = IntakeService(stub_extract(ExtractionResult(origin="SFO", destinations=["SEA"]), TRIP))
    api._runner = runner = RecordingRunner()

    async def scenario():
        async with create_connected_server_and_client_session(mcp_server()._mcp_server) as client:
            started = structured(await client.call_tool("start_trip", {"message": "SFO to Seattle"}))
            assert started["status"] == "clarification_needed" and started["questions"]
            answered = structured(await client.call_tool("answer_trip", {
                "request_id": started["request_id"], "message": "April 12-16 2027, 2 adults, 1 room, $1,800"}))
            assert answered["status"] == "awaiting_confirmation"
            assert runner.confirmed == []  # no planning run, so no provider search, before confirmation
            refused = await client.call_tool("confirm_trip", {"request_id": started["request_id"],
                                                              "draft_version": answered["draft_version"], "live": True})
            assert refused.isError and "PLANNER_LIVE_TOKEN" in refused.content[0].text
            assert runner.confirmed == []

    asyncio.run(scenario())


@pytest.mark.skipif(not (DATABASE_URL and REDIS_URL), reason="set TEST_DATABASE_URL and TEST_REDIS_URL to run")
def test_an_mcp_client_plans_a_trip_end_to_end_with_tagged_traces(monkeypatch):
    monkeypatch.setenv("LIVE_MODE_TOKEN", "operator-secret")
    seen = {"searches": 0, "channel": set()}

    async def scenario():
        graph = FixtureGraph()
        tool = graph.retrieved
        async with Planner(graph) as planner:
            original = planner.runner.graph.astream

            def astream(*args, **kwargs):
                seen["channel"].add(CLIENT_CHANNEL.get())  # the planning task keeps the request's client tag
                seen["searches"] += 1
                return original(*args, **kwargs)

            planner.runner.graph.astream = astream
            api._intake = IntakeService(stub_extract(TRIP))
            api._runner = planner.runner
            server = mcp_server(live_token="operator-secret")
            async with create_connected_server_and_client_session(server._mcp_server) as client:
                started = structured(await client.call_tool("start_trip", {
                    "message": "Two of us from SFO to Seattle, April 12-16 2027, one room, $1,800."}))
                assert started["status"] == "awaiting_confirmation" and seen["searches"] == 0
                assert not tool.is_set()
                outcome = structured(await client.call_tool("confirm_trip", {
                    "request_id": started["request_id"], "draft_version": started["draft_version"], "live": True}))
                assert outcome["status"] == "delivered" and seen["searches"] == 1
                plan = outcome["plan"]
                assert plan["alternatives"][0]["destination"] == "SEA"
                assert "operator-secret" not in json.dumps(outcome)  # the token never comes back
                saved = structured(await client.call_tool("get_plan", {"plan_version_id": plan["plan_version_id"]}))
                assert saved["result"]["plan_version_id"] == plan["plan_version_id"]
                again = structured(await client.call_tool("check_trip", {"request_id": started["request_id"]}))
                assert again["status"] == "delivered"
        assert seen["channel"] == {"mcp"}

    asyncio.run(scenario())


def test_an_mcp_request_tags_its_traces_and_web_requests_do_not():
    token = CLIENT_CHANNEL.set("mcp")
    try:
        tagged = tracing_config("r", "t", "start")["metadata"]
    finally:
        CLIENT_CHANNEL.reset(token)
    assert "client:mcp" in tagged["langfuse_tags"] and tagged["planner_client"] == "mcp"
    plain = tracing_config("r", "t", "start")["metadata"]
    assert not any(tag.startswith("client:") for tag in plain["langfuse_tags"]) and "planner_client" not in plain


def test_load_test_requests_are_not_traced():
    token = CLIENT_CHANNEL.set("loadtest")
    try:
        config = tracing_config("r", "t", "start")
    finally:
        CLIENT_CHANNEL.reset(token)
    assert "callbacks" not in config and "langfuse_tags" not in config["metadata"]
