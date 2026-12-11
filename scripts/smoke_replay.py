"""Smoke check of a running copilot in Replay mode: no model or provider call is made.

    uv run python -m scripts.smoke_replay --base-url http://127.0.0.1:8000

Runs every recorded scenario through the public HTTP API, the way the UI does, and checks the
trace each one leaves: the UI is served, a plan arrives, the blocked explanation is caught and
rewritten, and the failed provider call is retried. Prints one JSON line per check and exits
non-zero if any check fails.
"""
import argparse
import json
import sys
import time
from uuid import uuid4

import httpx

CONTEXT = {"timezone": "America/Los_Angeles", "locale": "en-US"}


def terminal_event(client: httpx.Client, base: str, request_id: str) -> dict:
    with client.stream("GET", f"{base}/requests/{request_id}/events") as events:
        for line in events.iter_lines():
            if line.startswith("data: "):
                event = json.loads(line[6:])
                if event["kind"] in ("result", "error"):
                    return event
    raise RuntimeError("the progress stream ended without a terminal event")


def trace_steps(client: httpx.Client, base: str, request_id: str) -> list[dict]:
    """Every trace event so far; the stream stays open, so reading stops at the save step or a short silence."""
    steps: list[dict] = []
    try:
        with client.stream("GET", f"{base}/requests/{request_id}/trace", timeout=httpx.Timeout(30, read=6)) as events:
            for line in events.iter_lines():
                if line.startswith("data: "):
                    steps.append(json.loads(line[6:]))
                    if steps[-1]["step"] == "save_plan_version" and steps[-1]["status"] != "running":
                        break
    except httpx.ReadTimeout:
        pass
    return steps


def run_scenario(client: httpx.Client, base: str, scenario: dict) -> dict:
    request_id = str(uuid4())
    state = client.post(f"{base}/conversations", json={**CONTEXT, "request_id": request_id,
                                                         "message": scenario["turns"][0]}).raise_for_status().json()
    for turn in scenario["turns"][1:]:
        state = client.post(f"{base}/conversations/{request_id}/messages",
                            json={**CONTEXT, "message": turn}).raise_for_status().json()
    if state["status"] != "awaiting_confirmation":
        return {"ok": False, "reason": f"status {state['status']} before confirmation"}
    client.post(f"{base}/conversations/{request_id}/confirm",
                json={"draft_version": state["draft_version"]}).raise_for_status()
    final = terminal_event(client, base, request_id)
    steps = trace_steps(client, base, request_id)
    seen = {(step["step"], step["status"]) for step in steps}
    names = [step["step"] for step in steps]
    problems = []
    if final["kind"] != "result":
        problems.append("no plan was delivered")
    if not {"extract_request", "validate_fields", "total_and_rank", "save_plan_version"} <= set(names):
        problems.append("the trace is missing a core step")
    if any(step["mode"] != "replay" for step in steps):
        problems.append("a step did not run in replay mode")
    if scenario["id"] == "missing-details" and ("write_question", "ok") not in seen:
        problems.append("no clarifying question was traced")
    if scenario["id"] == "bad-explanation" and not (
            ("check_explanation", "blocked") in seen and ("check_explanation", "ok") in seen):
        problems.append("the wrong amount was not blocked and then rewritten")
    if scenario["id"] == "api-hiccup" and not any(status == "retry" for _, status in seen):
        problems.append("the failed provider call was not retried")
    return {"ok": not problems, "problems": problems, "steps": len({step["step_id"] for step in steps}),
            "plan_version_id": (final.get("result") or {}).get("plan_version_id")}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    base = parser.parse_args().base_url.rstrip("/")
    failed = False

    def report(name: str, ok: bool, **detail) -> None:
        nonlocal failed
        failed = failed or not ok
        print(json.dumps({"check": name, "ok": ok, **detail}))

    with httpx.Client(timeout=60) as client:
        ready = client.get(f"{base}/ready")
        report("ready", ready.status_code == 200)
        page = client.get(f"{base}/")
        report("ui_served", page.status_code == 200 and "Harbor" in page.text)
        demo = client.get(f"{base}/demo/scenarios").json()
        report("replay_default", demo["replay"] is True and len(demo["scenarios"]) >= 4, scenarios=len(demo["scenarios"]))
        for scenario in demo["scenarios"]:
            started = time.perf_counter()
            try:
                outcome = run_scenario(client, base, scenario)
            except Exception as exc:  # one failed scenario must not hide the others
                outcome = {"ok": False, "problems": [type(exc).__name__]}
            report(f"scenario:{scenario['id']}", outcome.pop("ok"), seconds=round(time.perf_counter() - started, 1),
                   **outcome)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
