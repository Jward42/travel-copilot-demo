"""Load test of the hosted Planner in fixture mode: chat, confirm, and wait for the plan.

    uv sync --group load
    scripts/load_test.sh https://<planner> before   # 10, 25, then 50 travelers, 45 s each

Each simulated traveler sends one complete trip message (recorded SFO -> SEA prices, so no provider
search runs), confirms it, and reads the progress stream until the plan arrives, then waits about 10 s.
Each load level is a separate run, so each gets its own p50 and p95. One flow costs about USD 0.003 in
model calls (one extraction and one explanation); the three levels make about 240 flows, about USD 0.75.
The Planner's per-address rate limit must be raised for the test window.
"""
import json
import time

from locust import HttpUser, between, events, task

MESSAGE = "Two of us from SFO to Seattle, May 14 to 17 2027, one room. What would it cost?"


class Traveler(HttpUser):
    wait_time = between(9, 11)

    def on_start(self):
        # The Planner skips Langfuse tracing for load-test requests, so a test does not use the trace quota.
        self.client.headers["X-Planner-Client"] = "loadtest"

    @task
    def plan_a_trip(self):
        started = time.perf_counter()
        with self.client.post("/conversations", json={"message": MESSAGE}, name="1 chat",
                              catch_response=True) as reply:
            if reply.status_code != 200 or reply.json().get("status") != "awaiting_confirmation":
                reply.failure(f"draft not ready: {reply.status_code} {reply.text[:120]}")
                return
            request_id = reply.json()["request_id"]
        with self.client.post(f"/conversations/{request_id}/confirm", name="2 confirm",
                              catch_response=True) as confirmed:
            if confirmed.status_code != 200:
                confirmed.failure(f"confirm failed: {confirmed.status_code}")
                return
        planned = time.perf_counter()
        outcome = "timeout"
        with self.client.get(f"/requests/{request_id}/events", name="3 plan stream", stream=True,
                             timeout=120, catch_response=True) as stream:
            for line in stream.iter_lines():
                if line and line.startswith(b"data:"):
                    kind = json.loads(line[5:])["kind"]
                    if kind in ("result", "error"):
                        outcome = kind
                        break
            if outcome != "result":
                stream.failure(f"plan did not arrive: {outcome}")
        now = time.perf_counter()
        events.request.fire(request_type="FLOW", name="4 plan ready after confirm", response_time=(now - planned) * 1000,
                            response_length=0, exception=None if outcome == "result" else RuntimeError(outcome))
        events.request.fire(request_type="FLOW", name="5 whole flow", response_time=(now - started) * 1000,
                            response_length=0, exception=None if outcome == "result" else RuntimeError(outcome))

