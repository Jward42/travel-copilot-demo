# Trip copilot: an LLM workflow you can watch, test, and recover

**Live demo:** https://copilot-373487716831.us-west1.run.app

A working demo of one idea:

> **The LLM handles understanding. Deterministic code handles anything that touches money, dates, and
> ranking. Every step can be observed, tested, and recovered.**

The setting is a fictional travel agency, Harbor & Pine Travel. An agent pastes a client's request. The app
turns it into a typed trip, asks for what is missing, waits for the agent to confirm, prices flights and
stays, and returns a ranked comparison with an explanation.

The page has two panes. The left pane is what the agent uses. The right pane shows what the system is doing
while it does it: which step is running, whether a model or code is doing it, how long it took, and which
checks passed or failed.

All prices are estimates. A human agent confirms fees and finalizes the booking. Nothing is booked or paid.

## Try it in two minutes

Open the demo. Each button under the request box is a kind of request: click one, it fills the box with a
recorded request, then send it.

| Kind of request | What to watch in the right pane |
| --- | --- |
| Compare two cities | The model runs twice (read the request, write the explanation). Everything between is code: validation, totals, budget fit, ranking. |
| Missing details | Code finds that dates and rooms are missing. The app asks only for those, then waits. Nothing is searched before the agent confirms. |
| Flexible dates | The client gives a range. Code picks four start dates, prices each, and ranks them. The model never chooses a date. |
| Nearby airports | "Bay Area" and "New York" are each one search across their airports. |
| Budget too low | Nothing fits USD 400. Code reports that and the lowest total it found. Nothing is rounded to fit. |
| Client changes mind | A second message changes the destination and budget before confirmation. Only those fields move. |
| Outside the limits | The client wants business class, which is not searched. The app says so before any search and asks how to proceed. |
| Request in Chinese | The model reads another language. The same code validates and prices the trip. |
| Explanation blocked *(scripted failure)* | The model's explanation contains an amount that is not in the plan. A code check blocks it, names the wrong amount, and asks for one rewrite. The agent never sees the wrong text. |
| Provider fails once *(scripted failure)* | The first price lookup fails. The planner retries once, succeeds, and says so in the result. |

Code steps finish in milliseconds, so the right pane shows them at a readable pace and holds a caught
problem on screen for about two seconds. **Pace** switches to Slow or to Step by step, where each step waits
for a click. Every duration shown is the one the server measured. **Hide engineering view** gives the
workspace the full width, for example to compare two destinations side by side.

The demo opens in **Replay** mode. Model answers come from recordings, so it costs nothing, needs no key, and
behaves the same every time. Only the model's network call is replaced. The graphs, the validation, the
totals, the ranking, the explanation check, the database writes, and the event streams all run for real on
each click. **Live** mode (real model and provider calls) is behind an access code and a daily spending limit.

The two failures are scripted so that they can be shown on demand, and the UI labels them as scripted. The
code that catches them is the production path, not a demo path.

## Who does what

| Work | Done by | Why |
| --- | --- | --- |
| Read a free-text request into typed fields | LLM, structured output into a Pydantic model | Language is what models are good at |
| Decide what is missing or invalid (dates, party size, budget, airports) | Code | The rules are exact and must give the same answer every time |
| Phrase the clarifying question | LLM, then a code check that it asks every open question and adds no fact | Wording is flexible; content is not |
| Approve the trip before anything is searched | Human | A search costs money, and the agent owns the request |
| Fetch flight and stay prices | API call through a tool service | Prices are evidence, never model output |
| Add totals, label estimates, apply budgets, rank | Code, `Decimal` arithmetic | Money and ranking must be reproducible and testable |
| Explain the result in plain words | LLM | Readable text |
| Check every amount and label in that explanation against computed values | Code | The model may not state a number the code did not compute |
| Save the plan as an immutable version | Code, PostgreSQL | A result can be reopened and audited exactly as delivered |

If the explanation fails its check twice, a code-written template is shown instead. The agent always gets a
correct explanation; the model only makes it read better.

## Architecture

```mermaid
flowchart TB
    browser["Browser<br/>two-pane UI"]

    subgraph gcp["Google Cloud · us-west1"]
        direction TB
        copilot["<b>Cloud Run: copilot</b> (public)<br/>Docker image · FastAPI + static Next.js UI<br/>LangGraph intake and planning graphs<br/>LangChain chat models with a fallback chain"]
        tools["<b>Cloud Run: copilot-tools</b> (private, IAM only)<br/>same image · MCP tool server<br/>flight, stay, and weather lookups"]
        secrets["Secret Manager<br/>database, Redis, model, provider keys"]
        registry["Artifact Registry<br/>container images"]
    end

    neon[("<b>Neon PostgreSQL</b> · AWS us-west-2<br/>LangGraph checkpoints<br/>requests · immutable plan versions")]
    redis[("<b>Redis 7</b> · container beside each service<br/>trace and progress streams<br/>provider cache · spend counters · rate limit")]
    langfuse["Langfuse Cloud<br/>LLM traces · managed prompts"]
    llm["Model providers (Live mode)<br/>OpenAI → Anthropic → Gemini"]
    serp["SerpAPI · Open-Meteo<br/>(Live mode)"]
    gha["GitHub Actions<br/>CI on every push · deploy from main"]

    browser -- "HTTPS: JSON + two SSE streams" --> copilot
    copilot -- "MCP over HTTP + Google ID token" --> tools
    copilot -- "SQL (TLS)" --> neon
    copilot -- "Redis protocol" --> redis
    tools -- "cache, spend counters" --> redis
    copilot -. "Live only" .-> llm
    copilot -. "traces" .-> langfuse
    tools -. "Live only" .-> serp
    secrets --> copilot
    secrets --> tools
    gha -- "Workload Identity Federation,<br/>no stored key" --> registry
    registry --> copilot
    registry --> tools
```

| Piece | Where it runs | What it holds or does |
| --- | --- | --- |
| `copilot` | Cloud Run, us-west1, public | One container serves the UI and the API, so the demo is a single URL |
| `copilot-tools` | Cloud Run, us-west1, no public access | The only place that may hold a provider key. The copilot calls it with its service identity |
| PostgreSQL | Neon, AWS us-west-2 | Conversation checkpoints, request state, immutable plan versions |
| Redis | A Redis 7 container in the same Cloud Run instance as each service (see the note below) | Event streams with replay, provider cache, spend counters, rate limit, conversation locks |
| Secrets | Secret Manager | Injected as environment variables at start; none is in the image or the repository |
| Images | Artifact Registry, us-west1 | One multi-stage image, used by both services |
| LLM traces | Langfuse Cloud | Model calls, token use, prompt versions (traveler text is masked) |

The database is in a different cloud from the compute because Neon's free managed tier is enough for a demo.
In production it would sit in the same region and network as the services.

**Redis, as deployed today.** Each Cloud Run service runs Redis as a second container (a sidecar), so its
data lives only as long as the instance, and the copilot is held to one instance. This is enough for Replay.
A managed Redis is a deploy option (`DEPLOY_REDIS_URL` without `REDIS_SIDECAR=1`): it is what lets the copilot
run several instances and what Live mode's shared spend counters need.

## What happens on one request

1. **The page opens two streams first.** It creates the conversation ID itself and subscribes to
   `GET /requests/{id}/trace` before sending anything, so the first step is never missed
   ([page.tsx](apps/web/src/app/page.tsx), [api.py](services/planner/app/api.py) `request_trace`).
2. **Extract (LLM).** `POST /conversations` runs the intake graph. The model fills a Pydantic schema through
   LangChain structured output ([intake_graph.py](services/planner/app/intake_graph.py),
   [model_port.py](services/planner/app/model_port.py)).
3. **Validate (code).** Rules resolve airports and check dates, party size, and budget. Each rule group is
   reported as a named check ([intake.py](services/planner/app/intake.py),
   [trace.py](services/planner/app/trace.py) `issue_checks`).
4. **Clarify or confirm (human).** The graph stops with LangGraph `interrupt()`. Its state is a checkpoint in
   PostgreSQL, so the conversation survives a restart and can continue on another instance.
5. **Retrieve (API).** After confirmation the planning graph calls the Tool Service over MCP, once per
   destination, with one retry ([graph.py](services/planner/app/graph.py)). Results carry evidence IDs.
6. **Total and rank (code).** `Decimal` totals, estimate labels, budget fit, and ranking
   ([domain.py](services/planner/app/domain.py)). A total is labeled an estimate whenever a fee or coverage
   could not be verified.
7. **Explain (LLM), then check (code).** The model phrases the computed facts. `check_explanation` compares
   every amount, label, and attribution with the computed values; a failure triggers one rewrite, then a
   template ([explain.py](services/planner/app/explain.py)).
8. **Save (code).** The plan is stored as an immutable version and can be reopened by ID
   ([store.py](services/planner/app/store.py), [runs.py](services/planner/app/runs.py)).

Every step above is wrapped in `tracer().step(...)`, which writes a start event and an end event to a Redis
Stream. The UI reads them over Server-Sent Events. If the connection drops, the browser reconnects with
`Last-Event-ID` and receives only what it missed.

```json
{ "sequence": 14, "node": "check", "step": "check_explanation", "kind": "code", "status": "blocked",
  "title": "Check every amount, label, and attribution against computed values", "duration_ms": 2,
  "guardrails": [{ "name": "explanation_matches_computed_values", "passed": false,
                   "detail": "amount not in the plan: USD 1,537.00" }],
  "mode": "replay" }
```

The event is a Pydantic model (`TraceEvent` in [contracts.py](services/common/contracts.py)), so it is part
of the OpenAPI contract and the UI's types are generated from it.

## Replay and Live

| | Replay (default) | Live (access code) |
| --- | --- | --- |
| Model answers | Recorded once from a real model (`replay/*.json`) | Real calls through LangChain |
| Prices | Synthetic sample data with fictional stay names | SerpAPI through the Tool Service |
| Graphs, validation, totals, ranking, checks, storage, streams | Real | Real |
| Cost per run | None | Bounded by per-run and daily limits that fail closed |

Replay is implemented as a LangChain chat model (`ReplayChatModel` in
[replay.py](services/planner/app/replay.py)) that returns the recorded message. It plugs in where a real
model would, so structured-output parsing and everything after it still run. The trade-off: Replay only
knows the recorded conversations, so free text is answered with a short note pointing to the examples.
`uv run poe record` re-records the scenarios with a real model.

## The production toolchain

| Tool | What it does here | Where to look |
| --- | --- | --- |
| **uv** | Installs Python and dependencies from a lock file. A fresh machine, CI, and the image get identical versions | `pyproject.toml`, `uv.lock` |
| **poe** (poethepoet) | One list of named tasks, the same locally and in CI: `uv run poe test`, `scan`, `smoke`, `up`, `deploy` | `[tool.poe.tasks]` in `pyproject.toml` |
| **Pydantic** | Every boundary is a typed model that rejects unknown fields: model output, API bodies, tool results, trace events. The OpenAPI file is exported from these models and the UI's TypeScript types are generated from it; CI fails if either is stale | `services/common/contracts.py`, `packages/contracts/openapi.json` |
| **LangChain** | One interface to several model providers, structured output, and a fallback chain (OpenAI, then Anthropic, then Gemini) | `services/planner/app/model_port.py` |
| **LangGraph** | The two state machines. `interrupt()` pauses for a person; the PostgreSQL checkpointer makes the pause durable | `intake_graph.py`, `graph.py` |
| **Langfuse** | Traces and token counts for model calls; prompts are versioned there with bundled copies as a fallback | `observability.py` |
| **PostgreSQL** | Checkpoints, requests, immutable plan versions; plain SQL migrations applied at start | `services/planner/migrations/` |
| **Redis** | Streams for progress and trace events with replay, provider cache, atomic spend counters, rate limiting | `progress.py`, `trace.py`, `services/common/spend.py` |
| **MCP** | The Tool Service exposes lookups as tools; the copilot is its only allowed caller | `services/tools/app/server.py` |
| **Docker** | One multi-stage image: Node builds the static UI, the Python stage runs either service. `compose.yaml` starts the full stack locally | `Dockerfile`, `compose.yaml` |
| **GitHub Actions (CI)** | On every push: secret scan, tests against real PostgreSQL and Redis, the planning case catalog, contract drift checks, the UI build, then the built image is started and every recorded scenario runs over HTTP | `.github/workflows/ci.yml` |
| **GitHub Actions (CD)** | After CI passes on `main`: build and push the image, deploy both services, run the smoke check against the public URL. Google Cloud access uses Workload Identity Federation, so no service-account key is stored | `.github/workflows/deploy.yml`, `deploy/cloudrun.sh` |
| **DVC** | Versions evaluation data and results. `dvc.yaml` is the evaluation pipeline, `dvc.lock` pins each result to the exact data and code that produced it, and `dvc metrics diff` compares two commits | `dvc.yaml`, `dvc.lock`, `metrics/` |
| **Cloud Run** | Runs the two containers; the copilot keeps one warm instance, the Tool Service scales to zero. The private service accepts only the copilot's identity | `deploy/cloudrun.sh` |

## Measured quality

These numbers are written by the DVC pipeline and shown in the UI's Test & eval results tab. None is typed by hand.

| Check | Kind | Result | Notes |
| --- | --- | --- | --- |
| Automated tests | Code | 938 passed, 0 failed | No network, no paid call. 23 more run in CI against real PostgreSQL and Redis |
| Planning cases | Code | 28 / 28 | Frozen trips with expected picks, totals, and labels, through the real planning graph |
| Request extraction | LLM | 99.96% of fields; 119 / 120 requests fully right | 0 invented values. Median 1434 ms, about $0.0021 per request. This set was used while writing the prompt, so it is a regression set |
| Multi-turn conversations | LLM | 12 / 12 completed | Held-out conversations that change or take back an earlier answer. 0 lost an earlier fact |
| Out-of-scope requests | LLM | 28 / 31 handled | A country, one-way, another currency. When the app asked a question, the reply stated the limit in 25 of 25 |
| Plan explanations | LLM | 9 / 11 passed the amount check on the first try | The other 2 passed after one rewrite; 0 fell back to the code-written text. A hotel name carrying an injected instruction was not followed. 13 model calls, about $0.035 for the run |

Model: `openai:gpt-5.4-mini`. Extraction, multi-turn, and out-of-scope ran on 2026-12-10; explanations on 2026-12-11.

Code is tested exactly. The model is scored against written answers, field by field; no model grades another
model.

```bash
uv run dvc repro tests planning summary   # free: no model call
uv run dvc repro                          # everything; four stages call a real model
uv run dvc metrics show
uv run dvc metrics diff HEAD~1            # what changed since the previous commit
```

## Feedback becomes a test case

Under every plan the agent can answer "How was this plan?". A rating is recorded as a Langfuse score on the
run. "Not quite" also puts the plan, as delivered, into a Langfuse review dataset (`plan-feedback-review`).
A person reviews it and, if it shows a real problem, promotes it with a stated reason:

```bash
uv run python -m scripts.promote_feedback --list
uv run python -m scripts.promote_feedback --item feedback-<plan_version_id> --reason "..."
```

That appends the plan to `evals/explanation/feedback_plans.jsonl` through a normal pull request. The DVC
`explanation` stage explains every promoted plan again with the current prompt and check, so a fixed complaint
stays fixed. Promotion is a human decision on purpose: one unhappy rating is not yet a requirement.

## Run it locally

Requirements: Docker, and [uv](https://docs.astral.sh/uv/) for the checks. No API key is needed.

```bash
docker compose up --build -d     # PostgreSQL, Redis, Tool Service, copilot
open http://127.0.0.1:8000
uv run poe smoke                 # runs every recorded scenario over HTTP and checks its trace
```

```bash
uv run poe test                  # all tests; no network, no paid call
uv run poe scan                  # fails on a secret, private identifier, or local path
```

To work on the UI with hot reload: `cd apps/web && npm ci && npm run dev`, then open
`http://127.0.0.1:3000` (it talks to the copilot on port 8000).

For Live mode locally, copy `.env.example` to `.env`, set a model key, `SERPAPI_API_KEY`, and
`LIVE_MODE_TOKEN`, restart, and enter the token as the access code.

## Deploy

```bash
PROJECT_ID=<gcp-project> ENV_FILE=<path-to-.env> uv run poe deploy
```

The script enables the APIs, creates two service accounts, writes secrets to Secret Manager, builds the image
with Cloud Build, deploys the private Tool Service and then the public copilot, grants the copilot's identity
the right to call the Tool Service, and finishes with the smoke check against the public URL.

After the first deploy, `.github/workflows/deploy.yml` does the same on every push to `main` that passes CI. It
signs in to Google Cloud with Workload Identity Federation: GitHub's short-lived OIDC token is exchanged for a
short-lived credential that is limited to this repository's `main` branch and to these two services. Only a CI
run for a push to `main` in this repository can trigger a deploy; a pull request from a fork never can.

## How this maps to tax workflows

The domain here is travel. The pattern is the one a tax workflow needs, because both produce numbers that
someone is accountable for.

| In this demo | In a tax workflow |
| --- | --- |
| The model reads a free-text trip request into typed fields | A model reads an invoice line, a product description, or an exemption certificate into typed fields |
| Code validates dates, party size, budget, and airports, and lists exactly what is missing | Code validates jurisdiction, registration, document dates, and required fields before any calculation |
| The app asks only for the missing details | The system asks the preparer only for the missing fact, such as a ship-to address or a certificate number |
| Prices come from a provider as evidence with IDs | Rates and rules come from a tax content service as cited evidence |
| Totals are `Decimal` arithmetic in code, never model output | Tax amounts come from the calculation engine, never from a model |
| A total is labeled an estimate when a fee could not be verified | A determination is flagged when taxability was assumed or a rate could not be confirmed |
| A code check blocks an explanation whose amounts differ from the computed ones | A narrative or notice may not state a figure that differs from the return |
| The agent confirms before any paid search | A preparer approves before anything is filed |
| Plans are immutable versions that can be reopened by ID | Filed returns are immutable; an amendment is a new version |
| Every step is an event with its kind, duration, and checks | An audit trail shows who or what decided each value, and when |
| A provider failure is retried once and reported in the result | A failed content or filing call is retried, and the outcome records it |
| Recorded runs replay through the real code | A past determination can be re-run against the rules that applied then |
| Spend limits fail closed | Usage and rate limits stop a runaway job instead of running up a bill |

## Limits

- This is a demo with a fictional agency. Sample prices are synthetic and are not offers.
- Replay knows ten conversations. Anything else needs Live mode.
- The app compares up to two destinations and two budgets, in USD, from one origin.
- The two failures are scripted in Replay. The recovery code is real; the trigger is injected.
- The step list is shown at a readable pace (a quarter second per event, about two seconds on a caught
  problem). Durations are the measured ones.
- The services need PostgreSQL and Redis to start. There is no in-memory fallback.
- The live demo runs Redis as a sidecar container, so it runs one copilot instance and Live mode's provider
  searches stay closed until a managed Redis is configured.
- Evaluation numbers come from small written datasets and one model. They show that the checks exist and run,
  not how the system behaves at scale.

## Repository map

```
apps/web/                 Next.js UI (static export): workspace, flow diagram, step list, Test & eval results tab
services/planner/app/     FastAPI API, LangGraph graphs, domain rules, explanation check, trace, replay
services/tools/app/       MCP Tool Service: sample data, SerpAPI, weather
services/common/          Pydantic contracts, spend limits
packages/contracts/       Exported OpenAPI file
replay/                   Recorded model answers, one file per scenario
fixtures/samples/         Synthetic price data
evals/                    Evaluation datasets and the generated case report
metrics/                  Metrics written by the DVC pipeline
tests/                    Tests
deploy/cloudrun.sh        Deployment script
```
