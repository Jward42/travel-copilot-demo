"""Record the model answers for the demo's Replay scenarios (paid model calls; about 35 in total).

    uv run poe record            # every scenario
    uv run poe record two-cities # one scenario

Each scenario is a scripted conversation. The script runs it once through the real intake graph, the
planning graph with the synthetic sample pools, and a real model, and stores every model answer in
`replay/<id>.json`. Replay mode (services/planner/app/replay.py) later returns those answers through
the same LangChain path, so the public demo makes no paid call.

Two scenarios carry a deliberate fault, marked `scripted_failure` and labeled in the UI:
- `bad-explanation`: the first explanation is the model's own text with one amount changed, so the
  amount check must block it; the rewrite is the model's real answer to the listed violations.
- `api-hiccup`: the first provider call fails, so the retry must recover.
"""
import asyncio
import json
import re
import sys
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from services.common.contracts import ConfirmedTripRequest
from services.common.env import load_env
from services.planner.app.explain import check_explanation
from services.planner.app.graph import build_planning_graph
from services.planner.app.intake import to_trip_draft
from services.planner.app.intake_graph import IntakeService
from services.planner.app.model_port import ModelPort
from services.planner.app.replay import REPLAY_DIR, REPLAY_NOW, normalize
from services.tools.app.retrieval import fixture_envelope

TIMEZONE = "America/Los_Angeles"
SCENARIOS = [
    {"id": "two-cities", "order": 1, "category": "Compare two cities", "label": "Two cities, two budgets",
     "description": "A complete request. Two destinations are priced from separate pools and two budgets are "
                    "applied in code.",
     "turns": ["Two of us from SFO to Seattle or Portland, May 14 to 17 2027, one room, budgets $1,000 and $1,400."]},
    {"id": "missing-details", "order": 2, "category": "Missing details", "label": "Missing details",
     "description": "The request leaves out dates and rooms. Code finds what is missing and the app asks only "
                    "for that.",
     "turns": ["A couple wants a long weekend in Seattle from San Francisco, budget around $1,200.",
               "May 14 to 17 2027, one room."]},
    {"id": "flexible-dates", "order": 3, "category": "Flexible dates", "label": "Any three nights in a range",
     "description": "The client gives a date range, not dates. Code picks a bounded set of start dates, prices "
                    "each, and ranks them.",
     "turns": ["Two adults from SFO to Seattle, any 3 nights between May 2 and May 17 2027, one room, "
               "budget $1,200."]},
    {"id": "nearby-airports", "order": 4, "category": "Nearby airports", "label": "A city with several airports",
     "description": "The Bay Area and New York are each one search across their airports. Each option says which airport it uses.",
     "turns": ["Two adults from the Bay Area to New York, May 14 to 17 2027, one room, budget $2,400."]},
    {"id": "over-budget", "order": 5, "category": "Budget too low", "label": "Nothing fits the budget",
     "description": "No option fits. Code says so and shows the lowest total it found; nothing is rounded down "
                    "to fit.",
     "turns": ["Two adults from SFO to Seattle, May 14 to 17 2027, one room, budget $400."]},
    {"id": "change-of-mind", "order": 6, "category": "Client changes mind", "label": "A change before confirming",
     "description": "The client changes the destination and budget after the draft is ready. Only the changed "
                    "fields move.",
     "turns": ["Two adults from SFO to Seattle, May 14 to 17 2027, one room, budget $1,200.",
               "Actually make it Portland, and raise the budget to $1,400."]},
    {"id": "outside-limits", "order": 7, "category": "Outside the limits", "label": "A requirement the app cannot meet",
     "description": "Business class is not searched. The app says so before searching and asks how to proceed.",
     "turns": ["Two adults from SFO to Seattle, May 14 to 17 2027, one room, budget $3,000. They must fly "
               "business class.",
               "Economy is fine."]},
    {"id": "chinese-request", "order": 8, "category": "Request in Chinese", "label": "Another language",
     "description": "The model reads a request written in Chinese. The same code validates and prices it.",
     "turns": ["两位成人从旧金山飞西雅图,2027年5月14日到17日,一间房,预算1200美元。"]},
    {"id": "bad-explanation", "order": 9, "category": "Explanation blocked", "label": "Explanation blocked",
     "scripted_failure": "The first explanation contains an amount that is not in the plan. The amount check "
                         "blocks it and asks for one rewrite.",
     "description": "The model writes a wrong amount. Code catches it before the agent sees it.",
     "turns": ["Two adults from SFO to Portland, May 14 to 17 2027, one room, budget $1,400."]},
    {"id": "api-hiccup", "order": 10, "category": "Provider fails once", "label": "Provider call fails once",
     "tool_faults": 1,
     "scripted_failure": "The first provider call fails. The planner retries once and says so in the result.",
     "description": "A provider error is retried once, and the plan still arrives.",
     "turns": ["From the Bay Area to Irvine, May 14 to 17 2027, two adults, one room, budget $1,100. "
               "Cheapest matters most."]},
]
AMOUNT = re.compile(r"USD\s?([0-9][0-9,]*)(?:\.[0-9]{2})?")


def entry(call, **fields) -> dict:
    return {"model": call.model, "prompt_version": call.prompt_version, "input_tokens": call.input_tokens,
            "output_tokens": call.output_tokens, "latency_ms": call.latency_ms, **fields}


class Recorder:
    def __init__(self, port: ModelPort, scenario: dict):
        self.port, self.scenario = port, scenario
        self.calls: dict[str, dict[str, dict]] = {"extract": {}, "suggest": {}, "clarify": {}, "explain": {}}
        self.plan = None

    async def extract(self, *, message, **fields):
        call = await self.port.extract(message=message, **fields)
        self.calls["extract"][normalize(message)] = entry(
            call, output=call.result.model_dump(mode="json", exclude_defaults=True))
        return call

    async def suggest(self, **fields):
        call = await self.port.suggest(**fields)
        self.calls["suggest"]["ideas"] = entry(call, output=call.result.model_dump(mode="json"))
        return call

    async def clarify(self, *, message, **fields):
        call = await self.port.clarify(message=message, **fields)
        self.calls["clarify"][normalize(message)] = entry(call, text=call.text)
        return call

    async def explain(self, *, facts, violations, config=None):
        call = await self.port.explain(facts=facts, violations=violations, config=config)
        if violations:
            self.calls["explain"]["rewrite"] = entry(call, text=call.text)
            return call
        if self.scenario["id"] != "bad-explanation":
            self.calls["explain"]["first"] = entry(call, text=call.text)
            return call
        match = AMOUNT.search(call.text)
        if match is None:
            raise RuntimeError("the explanation has no amount to change")
        wrong = f"USD {int(Decimal(match.group(1).replace(',', ''))) + 137:,}.00"
        faulty = call.text[:match.start()] + wrong + call.text[match.end():]
        self.calls["explain"]["first"] = entry(call, text=faulty, injected_fault={
            "changed": match.group(0), "to": wrong, "note": "one amount changed on purpose for this scenario"})
        return replace(call, text=faulty)


async def record(scenario: dict, port: ModelPort) -> dict:
    recorder = Recorder(port, scenario)
    intake = IntakeService(recorder.extract, suggest=recorder.suggest, clarify=recorder.clarify,
                           clock=lambda: REPLAY_NOW)
    request_id = str(uuid4())
    state = await intake.start(scenario["turns"][0], timezone_name=TIMEZONE, request_id=request_id)
    for turn in scenario["turns"][1:]:
        if state.status not in ("clarification_needed", "awaiting_confirmation"):
            raise RuntimeError(f"{scenario['id']}: cannot continue with {turn!r} from {state.status}")
        state = await intake.reply(request_id, turn, timezone_name=TIMEZONE)
    if state.status != "awaiting_confirmation":
        raise RuntimeError(f"{scenario['id']}: not ready to confirm: {state.status} {state.questions}")
    draft = to_trip_draft(state.draft)
    await intake.confirm(request_id)
    request = ConfirmedTripRequest.model_validate({**draft.model_dump(mode="json"), "request_id": request_id,
                                                   "confirmed_at": datetime.now(timezone.utc)})

    async def tool(query):
        return fixture_envelope(query, "complete")

    result = (await build_planning_graph(recorder.explain, tool=tool).ainvoke(
        {"request": request, "trace_id": "record", "execution_mode": "fixture", "warnings": []}))["result"]
    explanation = result.explanation
    if scenario["id"] == "bad-explanation":
        if explanation.source != "model" or explanation.attempts != 2:
            raise RuntimeError(f"bad-explanation: expected a blocked first attempt and a passing rewrite, got "
                               f"{explanation.source} after {explanation.attempts} attempt(s): {explanation.violations}")
    elif explanation.source != "model" or explanation.attempts != 1 or check_explanation(explanation.text, result):
        raise RuntimeError(f"{scenario['id']}: the explanation did not pass on the first attempt: "
                           f"{explanation.violations}")
    recorder.calls = {purpose: calls for purpose, calls in recorder.calls.items() if calls}
    return {**scenario, "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "calls": recorder.calls}


async def main(only: list[str]) -> int:
    load_env()
    port = ModelPort(max_retries=2)
    REPLAY_DIR.mkdir(exist_ok=True)
    for scenario in SCENARIOS:
        if only and scenario["id"] not in only:
            continue
        for attempt in (1, 2, 3):  # a model may phrase an explanation that fails the check; record a clean run
            try:
                recorded = await record(scenario, port)
                break
            except RuntimeError as exc:
                print(f"  attempt {attempt} not usable: {exc}", file=sys.stderr)
        else:
            return 1
        path = REPLAY_DIR / f"{scenario['id']}.json"
        path.write_text(json.dumps(recorded, indent=2, ensure_ascii=False) + "\n")
        count = sum(len(calls) for calls in recorded["calls"].values())
        print(f"{path}: {count} model answers recorded")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
