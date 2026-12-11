"""Hosted traces must not inherit Cloud Run's sampling decision.

Cloud Run adds a W3C `traceparent` header to every request, often marked not
sampled. FastAPI 0.142's native telemetry made that the parent of every span in
the request once Langfuse configured a tracer provider, so the Planner's
LangChain traces were silently not recorded on most hosted requests.
"""
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

from services.planner.app import api

UNSAMPLED = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00"


def test_an_unsampled_incoming_traceparent_does_not_suppress_planner_spans(monkeypatch):
    provider = TracerProvider()  # default sampler: parent-based, always-on for roots
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: provider)

    async def probe():
        with provider.get_tracer("probe").start_as_current_span("planner-work") as span:
            return {"recording": span.is_recording()}

    api.app.add_api_route("/__trace_probe", probe)
    try:
        response = TestClient(api.app).get("/__trace_probe", headers={"traceparent": UNSAMPLED})
    finally:
        api.app.router.routes[:] = [route for route in api.app.router.routes
                                    if getattr(route, "path", "") != "/__trace_probe"]
    assert response.json() == {"recording": True}
