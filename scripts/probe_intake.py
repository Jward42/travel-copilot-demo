"""Probe intake rules with the real model on realistic phrasings, in memory, with no provider call.

    uv run --no-sync python -m scripts.probe_intake --max-calls 60 [--runs 2] [--only hawaii,states] [--set casual]

Each probe is a short conversation. The script prints, per turn, the status, the open issue codes, and the
draft's route and dates, so a rule change can be compared with `main` on the same inputs before calling
anything a regression. Nothing is stored; model calls are bounded by --max-calls.
"""
import argparse
import asyncio
import json
import sys

from services.common.env import load_env
from services.planner.app.intake_graph import IntakeService
from services.planner.app.model_port import ModelPort

TODAY = "2026-11-01"
TRIP = "two adults, one room, December 24 to 28 2026, budget $3,000"
PROBES: dict[str, list[list[str]]] = {
    "hawaii": [[f"SFO/SJC to Hawaii, {TRIP}", "Honolulu"],
               [f"Bay Area to Hawaii, 6 days sometime between December 24 and 29 2026, two adults", "Oahu, one room, what would it cost?"]],
    "states": [[f"Boston to Florida, {TRIP}", "Orlando"], [f"SEA to California, {TRIP}", "San Diego"],
               [f"JFK to Texas, {TRIP}", "Austin"], [f"Boston to Puerto Rico, {TRIP}", "San Juan"]],
    "regions": [[f"SFO to the Caribbean, {TRIP}"], [f"SFO to Europe, {TRIP}"], [f"SFO to Tuscany, {TRIP}"],
                [f"SFO to the Amalfi Coast, {TRIP}"]],
    "islands": [[f"SFO to Oahu, {TRIP}"], [f"SFO to the Big Island, {TRIP}", "Kona"], [f"SFO to Bali, {TRIP}"],
                [f"SFO to the Greek islands, {TRIP}"], [f"SFO to the Canary Islands, {TRIP}"], [f"SFO to Santorini, {TRIP}"]],
    "no-airport": [[f"SFO to Napa, {TRIP}"], [f"SFO to Yosemite, {TRIP}"], [f"SFO to Lake Tahoe, {TRIP}"],
                   [f"SFO to the Grand Canyon, {TRIP}"], [f"SFO to Disneyland, {TRIP}"], [f"SFO to Disney World, {TRIP}"],
                   [f"SFO to Yellowstone, {TRIP}"], [f"SFO to Banff, {TRIP}"], [f"SFO to Cabo, {TRIP}"]],
    "airport-lists": [[f"SFO or OAK to Seattle, {TRIP}"], [f"Any NYC airport to Seattle, {TRIP}"],
                      [f"SEA to LAX/BUR/SNA, {TRIP}"], [f"Bay Area airports to Seattle, {TRIP}"]],
    "holidays": [["SFO to Seattle over Christmas, two adults, one room, budget $3,000"],
                 ["SFO to Seattle for Christmas week, two adults, one room, budget $3,000"],
                 ["SFO to Seattle for New Year's, two adults, one room, budget $3,000"],
                 ["SFO to Seattle for Thanksgiving weekend, two adults, one room, budget $3,000"],
                 ["SFO to Seattle for spring break, two adults, one room, budget $3,000"],
                 ["SFO to Seattle at the end of December, two adults, one room, budget $3,000"],
                 ["SFO to Seattle the first week of January, two adults, one room, budget $3,000"]],
    "length": [["SFO to Seattle, 6 days sometime in March 2027, two adults, one room, $3,000"],
               ["SFO to Seattle for a week in March 2027, two adults, one room, $3,000"],
               ["SFO to Seattle, 5 days 4 nights in March 2027, two adults, one room, $3,000"],
               ["SFO to Seattle Thursday to Sunday the week of March 8 2027, two adults, one room, $3,000"],
               ["SFO to Seattle for a long weekend in March 2027, two adults, one room, $3,000"],
               ["SFO to Seattle for two weeks in March 2027, two adults, one room, $3,000"]],
    "party": [["My wife and I and our two kids, SFO to Seattle, December 24 to 28 2026, one room, $3,000"],
              ["Family of four, SFO to Seattle, December 24 to 28 2026, one room, $3,000"],
              ["A couple, SFO to Seattle, December 24 to 28 2026, one room, $3,000"],
              ["Me and two friends, SFO to Seattle, December 24 to 28 2026, one room, $3,000"]],
    "budget": [["SFO to Seattle, December 24 to 28 2026, two adults, one room, around 3k"],
               ["SFO to Seattle, December 24 to 28 2026, two adults, one room, 3-4k"],
               ["SFO to Seattle, December 24 to 28 2026, two adults, one room, $3000 for everything"],
               ["SFO to Seattle, December 24 to 28 2026, two adults, one room, $200 a night"]],
}


# How travelers actually type: casual, partial, relative dates, follow-ups that answer by position or mood.
CASUAL: dict[str, list[list[str]]] = {
    "openers": [
        ["hey, thinking about a quick getaway somewhere warm in feb, just the two of us"],
        ["wanna go to vegas this weekend, 2 of us"],
        ["tokyo next month for about a week, 2 ppl", "haneda is fine"],
        ["thinking paris or rome in the spring, we're flexible, 2 adults"],
        ["cheap trip to mexico in jan, me and my gf, maybe 1500 bucks total", "cancun, jan 10-15, 1 room"],
        ["can u find me flights + hotel to NYC around thanksgiving, 2 adults, from sfo", "nov 25 to nov 29, one room, 2k"],
        ["we're 4 adults going to vegas for a bachelor party march 12-15 2027 from sfo, 2 rooms, 3k", "ok one room is fine"],
        ["my wife and I want to go to hawaii sometime in feb for like 5 days, budget around 4k, from SFO", "maui"],
        ["sfo to lax friday night back sunday, 2 adults, 1 room, 800"],
        ["how much would a long weekend in Seattle cost for 2? leaving from the bay area", "march 12 to 15 2027, one room"],
        ["3 of us, denver, mid december, 1 room, under 2k, from SJC", "dec 12 to 16"],
        ["Need a hotel and flight to Chicago for a conference Nov 10-12, just me, from SFO, $1200", "o'hare"],
        ["boston -> miami xmas week, family of 4 (2 kids), 1 room, 3k-ish", "dec 22 to 29"],
        ["going to london with my mom in may 2027, 10 days, from SFO, business class would be nice, 4k", "heathrow, may 2 to 12, one room"],
        ["LA to NYC, early march, few days, cheapest possible, 2 adults 1 room 1500", "3 nights"],
        ["we're thinking about going to cancun for new years, 2 adults 1 kid, from SFO, 1 room, 3k", "dec 29 to jan 3"],
        ["flights and hotel to orlando for spring break, 2 adults 2 kids, disney trip, from SFO, 1 room, 4k", "march 20 to 27 2027"],
        ["honeymoon in bali in june 2027, 2 weeks, we have about 6k, from SFO, one room"],
        ["I want to go somewhere in europe for 10 days in september 2027, budget 5k for 2, from SFO, 1 room", "lisbon"],
        ["nyc to vegas, leave thursday come back sunday, 2 guys, 1 room, whatever's cheapest", "jfk, nov 12 to 15"],
    ],
    "formats": [
        ["sfo to seattle 5/14-5/17 two adults one room $1,100"],
        ["Going to Denver 12/24 - 12/28. 2 adults. Budget 2500. From SFO, 1 room."],
        ["sf to honolulu, dec 24 -> dec 28, 2 adults 1 room, 3k"],
        ["Honolulu from SFO, Dec 24-28, couple, 1 room, 3000"],
        ["me + wife + 2 kids (4 and 7), sfo->orlando, feb 14-21, 1 room, $4k"],
        ["SFO Seattle May 14 17 2 adults 1 room 1100"],
        ["I don't have a budget, just want to know what a trip to Austin would run, 2 adults, March 5-9 2027, from SFO, 1 room"],
        ["looking at san diego early jan, 4 nights, from oakland, 2 adults, 1 room, 1800"],
        ["what's the cheapest I can do seattle for 2 people in may 2027, from SFO, 1 room", "3 nights"],
        ["Trip to Vegas! 3 nights, sometime between Nov 20 and Dec 5, two of us, one room, 1200 max, from SFO"],
        ["sfo to nyc, 12/5 to 12/9, 2 adults, one room, budget 2000, we'd prefer to fly into JFK"],
        ["SFO to Seattle, May 14-17 2027, 2 adults, 1 room, budget: 1.1k"],
        ["from sfo to seattle may 14 thru 17, 2027. two of us. one room. about $1100"],
    ],
    "follow-ups": [
        ["SFO or OAK to seattle, may 14 to 17 2027, 2 adults, 1 room, 1100", "either is fine"],
        ["SFO or OAK to seattle, may 14 to 17 2027, 2 adults, 1 room, 1100", "the first one"],
        ["sfo to new york, may 14 to 17 2027, 2 adults, 1 room, 2000", "whatever is cheapest"],
        ["sfo to hawaii, dec 24 to 28, 2 adults, 1 room, 3000", "honolulu i guess"],
        ["sfo to seattle, may 14 to 17 2027, 2 adults, 1100", "let's do 1 room"],
        ["sfo to seattle, 3 nights in may 2027, 2 adults, 1 room, 1100", "make it 4 nights instead"],
        ["sfo to seattle, may 14 to 17 2027, 2 adults, 1 room, 1100", "actually make that june 14 to 17"],
        ["sfo to seattle, may 14 to 17 2027, 2 adults, 1 room, 1100", "nvm, portland instead of seattle"],
        ["sfo to seattle, may 14 to 17 2027, 2 adults, 1 room", "2k"],
        ["sfo to seattle, may 14 to 17 2027, 1 room, 1100", "two"],
        ["sfo to seattle, may 14 to 17 2027, 2 adults, 1 room", "no budget, just estimate"],
        ["sfo to seattle, may 14 to 17 2027, 2 adults, 1 room", "not sure yet, what do you think it'd cost?"],
        ["sfo to japan, may 14 to 24 2027, 2 adults, 1 room, 5000", "tokyo", "narita"],
    ],
}


# A second batch: questions, typos, Chinese, relative dates, length and party words, changes of mind.
CASUAL2: dict[str, list[list[str]]] = {
    "questions": [
        ["is $2000 enough for 2 people to go to Cancun for 5 nights in Feb from SFO?", "feb 10 to 15, one room"],
        ["how much for a weekend in vegas? 2 of us from sfo", "nov 13 to 15, 1 room"],
        ["can you do flights + hotel to austin march 5-9 2027 for 2, from SFO? one room, no budget really"],
        ["what's the weather like in seattle may 14-17? 2 adults from sfo, 1 room, $1100"],
    ],
    "typos": [
        ["sfo to honululu dec 24 to 28, 2 adults, 1 room, 3000"],
        ["san fransisco to seatle may 14 to 17 2027, two adults, one room, 1100"],
        ["los angelas to new yrok, dec 5 to 9, 2 adults, 1 room, 2000", "jfk"],
    ],
    "chinese": [
        ["两个人从旧金山去夏威夷，12月24到28号，一间房，预算3000美元", "檀香山"],
        ["我们四个人想去西雅图，2027年5月14到17号，从SFO出发，一个房间，预算大概1500", "两个大人两个小孩"],
        ["从湾区去纽约，12月初，一个星期左右，两个人，想知道大概多少钱", "12月1号到8号，一间房"],
    ],
    "relative-dates": [
        ["sfo to seattle next friday to sunday, 2 adults, 1 room, 1100"],
        ["sfo to seattle in two weeks for 4 nights, 2 adults, 1 room, 1100"],
        ["sfo to vegas the weekend after next, 2 adults, 1 room, 900"],
        ["sfo to seattle at the end of the month for 3 nights, 2 adults, 1 room, 1100"],
        ["sfo to seattle tomorrow for 2 nights, 2 adults, 1 room, 1100"],
    ],
    "length-words": [
        ["sfo to seattle in may 2027, a couple nights, 2 adults, 1 room, 1100"],
        ["sfo to seattle in may 2027, a week or so, 2 adults, 1 room, 2000"],
        ["sfo to seattle in may 2027, 4ish nights, 2 adults, 1 room, 1100"],
        ["sfo to seattle in may 2027, 5-6 nights, 2 adults, 1 room, 1100", "5 nights"],
    ],
    "party-words": [
        ["me, my wife and the baby, sfo to honolulu dec 24 to 28, 1 room, 3000"],
        ["solo trip sfo to seattle may 14 to 17 2027, 1 room, 800"],
        ["just the 2 of us, sfo to seattle may 14 to 17 2027, 1 room, 1100"],
        ["a group of 5, sfo to vegas march 12 to 15 2027, 2 rooms, 4000", "ok one room"],
        ["6 adults sfo to vegas march 12 to 15 2027, 2 rooms, 5000", "fine, one room"],
    ],
    "budget-words": [
        ["sfo to seattle may 14 to 17 2027, 2 adults, 1 room, max 2k"],
        ["sfo to seattle may 14 to 17 2027, 2 adults, 1 room, 2000 bucks"],
        ["sfo to seattle may 14 to 17 2027, 2 adults, 1 room, $2k total for both"],
        ["sfo to seattle may 14 to 17 2027, 2 adults, 1 room, 1500 each"],
        ["sfo to seattle may 14 to 17 2027, 2 adults, 1 room, we can go up to 3000"],
        ["sfo to seattle may 14 to 17 2027, 2 adults, 1 room, not more than 2500"],
        ["sfo to seattle may 14 to 17 2027, 2 adults, 1 room, 2,000-2,500", "2500"],
        ["sfo to seattle may 14 to 17 2027, 2 adults, 1 room, as cheap as possible, no budget"],
    ],
    "extras": [
        ["SFO to Seattle May 14-17 2027 2 adults 1 room $1100, oh and we need a car"],
        ["SFO to Seattle May 14-17 2027 2 adults 1 room $1100, and make sure the hotel has a pool"],
        ["SFO to Seattle May 14-17 2027 2 adults 1 room $1100, can you book it for us?"],
    ],
    "changes": [
        ["sfo to seattle may 14 to 17 2027, 2 adults, 1 room, 1100", "actually forget seattle, let's do portland or vancouver"],
        ["sfo to seattle may 14 to 17 2027, 2 adults, 1 room, 1100", "add portland as well"],
        ["sfo to seattle or portland may 14 to 17 2027, 2 adults, 1 room, 1100", "drop portland"],
        ["sfo to seattle may 14 to 17 2027, 2 adults, 1 room, 1100", "scratch that, make it june 4 to 7"],
        ["sfo to seattle may 14 to 17 2027, 2 adults, 1 room, 1100", "one more person is coming"],
    ],
    "origin-forms": [
        ["we live in san jose, want to go to seattle may 14 to 17 2027, 2 adults, 1 room, 1100"],
        ["leaving out of oakland to seattle may 14 to 17 2027, 2 adults, 1 room, 1100"],
        ["based in SF, seattle may 14 to 17 2027, 2 adults, 1 room, 1100"],
    ],
    "dest-forms": [
        ["sfo to see my parents in phoenix may 14 to 17 2027, 2 adults, 1 room, 1100"],
        ["sfo to the vegas strip may 14 to 17 2027, 2 adults, 1 room, 1100"],
        ["sfo to downtown seattle may 14 to 17 2027, 2 adults, 1 room, 1100"],
        ["sfo to brooklyn may 14 to 17 2027, 2 adults, 1 room, 2000"],
        ["sfo to waikiki dec 24 to 28, 2 adults, 1 room, 3000"],
    ],
}


def summary(state) -> dict:
    draft = state.draft
    return {"status": state.status, "questions": [question[:70] for question in state.questions],
            "origin": draft.origin or f"{draft.origin_ambiguous}?", "groups": draft.airport_groups,
            "destinations": [*draft.destinations, *(f"{place}?" for place in draft.destinations_ambiguous)],
            "dates": [str(draft.outbound_date), str(draft.return_date), "flexible" if draft.flexible_dates else "fixed",
                      draft.nights], "party": [draft.adults, draft.children, draft.rooms],
            "budget": draft.budgets or ("cost discovery" if draft.cost_discovery else draft.budget_issue),
            "message": state.message[:160]}


async def run(model: str, max_calls: int, runs: int, only: set[str], probe_set: dict | None = None) -> None:
    from datetime import date
    port = ModelPort(model, fallback_model=None)
    service = IntakeService(port.extract, suggest=port.suggest, clarify=port.clarify)
    calls = 0
    for group, probes in (probe_set or PROBES).items():
        if only and group not in only:
            continue
        for turns in probes:
            for _ in range(runs):
                if calls + len(turns) > max_calls:
                    print(json.dumps({"stopped": "max calls reached", "calls": calls}))
                    return
                state = await service.start(turns[0], today=date.fromisoformat(TODAY))
                calls += 1
                print(json.dumps({"group": group, "turn": turns[0], **summary(state)}))
                for message in turns[1:]:
                    if state.status not in ("clarification_needed", "awaiting_confirmation", "suggestions_offered"):
                        break
                    state = await service.reply(state.request_id, message, today=date.fromisoformat(TODAY))
                    calls += 1
                    print(json.dumps({"group": group, "turn": message, **summary(state)}))
    print(json.dumps({"calls": calls}))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="openai:gpt-5.4-mini")
    parser.add_argument("--max-calls", type=int, required=True)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--only", default="", help="comma-separated probe groups")
    parser.add_argument("--set", choices=["classes", "casual", "casual2"], default="classes",
                        help="classes: the ambiguous-place and date classes; casual, casual2: how travelers actually type")
    args = parser.parse_args()
    load_env()
    probes = {"classes": PROBES, "casual": CASUAL, "casual2": CASUAL2}[args.set]
    asyncio.run(run(args.model, args.max_calls, args.runs, {item for item in args.only.split(",") if item}, probes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
