"""Optional Langfuse tracing: masked traveler text, session linking, and managed prompts.

Tracing is enabled only when Langfuse keys are configured. A tracing failure must
never change a planning result, so every entry point degrades to "no tracing".
"""
import asyncio
import os
import re
from contextvars import ContextVar
from functools import lru_cache
from typing import Any

from langchain_core.runnables import RunnableConfig, RunnableLambda

from services.common.env import load_env

REDACTED = "[traveler text redacted]"
TRAVELER_TEXT_KEYS = {"message", "pending_message"}
TRAVELER_ROLES = {"user", "human"}


def mask_traveler_text(*, data: Any, **_: Any) -> Any:
    """Redact raw traveler text before export; extracted fields and system prompts stay visible."""
    if isinstance(data, dict):
        role = data.get("role") or data.get("type")
        return {
            key: REDACTED if (key in TRAVELER_TEXT_KEYS and isinstance(value, str) and value)
            or (key == "content" and role in TRAVELER_ROLES)
            else mask_traveler_text(data=value)
            for key, value in data.items()
        }
    if isinstance(data, (list, tuple)):
        return [mask_traveler_text(data=item) for item in data]
    return data


@lru_cache(maxsize=1)
def langfuse_client():
    load_env()
    if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
        return None
    if os.environ.get("LANGFUSE_TRACING_ENABLED", "true").lower() == "false":
        return None
    from langfuse import Langfuse

    return Langfuse(mask=mask_traveler_text)


def callback_handler():
    """The Langfuse LangChain handler, naming the steps LangGraph leaves anonymous.

    When an interrupted node resumes, LangGraph runs an internal step with no name, which
    Langfuse would show as `<unknown>`; it is labeled after its node instead.
    """
    from langfuse.langchain import CallbackHandler

    class NamedStepHandler(CallbackHandler):
        def on_chain_start(self, serialized, inputs, *, metadata=None, **kwargs):
            if kwargs.get("name") is None and not serialized:
                kwargs["name"] = f"{(metadata or {}).get('langgraph_node', 'graph')} · internal step"
            return super().on_chain_start(serialized, inputs, metadata=metadata, **kwargs)

    return NamedStepHandler()


# Which client sent the current request ("mcp" for the MCP server); set per request by the API, and copied
# into the planning task the request starts, so its traces carry the same tag.
CLIENT_CHANNEL: ContextVar[str | None] = ContextVar("planner_client_channel", default=None)
KNOWN_CLIENTS = {"mcp", "loadtest"}


def tracing_config(request_id: str, trace_id: str, *tags: str, run_name: str = "intake") -> dict[str, Any]:
    """LangChain run config that groups every call for one request into one Langfuse session."""
    channel = CLIENT_CHANNEL.get()
    if channel == "loadtest":
        # Load tests are measured by locust and the logs, not traced: one test run sent about 20,000
        # Langfuse units in a day (the Core plan includes 100,000 a month).
        return {"metadata": {"langfuse_session_id": request_id, "trace_id": trace_id}, "run_name": run_name}
    tags = (*tags, f"client:{channel}") if channel else tags
    config: dict[str, Any] = {
        "metadata": {"langfuse_session_id": request_id, "langfuse_tags": ["planner", *tags], "trace_id": trace_id,
                     # Also as metadata: the public observations API returns metadata but not trace tags.
                     **({"planner_client": channel} if channel else {})},
        "run_name": run_name,
    }
    if langfuse_client() is not None:
        config["callbacks"] = [callback_handler()]
    return config


def eval_config(*tags: str) -> dict[str, Any] | None:
    """Callbacks for one eval task, so its model generation nests under the Langfuse experiment item.

    Without them an experiment item shows only the task and its scores, not the prompt
    version, tokens, cost, or latency of the call being evaluated.
    """
    if langfuse_client() is None:
        return None
    return {"callbacks": [callback_handler()], "metadata": {"langfuse_tags": ["eval", *tags]}}


def eval_items(client, dataset: str, case_ids) -> list:
    """Exactly one item per case: the newest active version of the stable `<dataset>-<case id>` item.

    Langfuse versions dataset items, so re-uploading a case adds a version and the dataset
    listing returns every version. Running each listed item ran some cases twice, broke the
    --max-calls bound, and double-weighted those cases in run averages.
    """
    wanted = {f"{dataset}-{case_id}" for case_id in case_ids}
    newest: dict[str, Any] = {}
    for item in client.get_dataset(dataset).items:
        if item.id in wanted and (item.id not in newest or item.created_at > newest[item.id].created_at):
            newest[item.id] = item
    items = [item for item in newest.values() if str(getattr(item, "status", "ACTIVE")).upper().endswith("ACTIVE")]
    if len(items) != len(wanted):
        raise RuntimeError(f"{dataset}: expected {len(wanted)} active case items, found {len(items)}")
    return items


def run_label(model: str, prompt_name: str, fallback: list[dict[str, str]], local_version: str, started) -> tuple[str, str]:
    """A dataset-run name that says which model and prompt version produced it."""
    version = managed_prompt(prompt_name, fallback, local_version)[2]
    return f"{model} · {version} · {started:%Y-%m-%dT%H:%M:%SZ}", version


def managed_prompt(name: str, fallback: list[dict[str, str]], local_version: str):
    """Return LangChain messages, the Langfuse prompt to link (or None), and a version label."""
    client = langfuse_client()
    if client is not None:
        try:
            # Evals set LANGFUSE_PROMPT_LABEL=candidate to score a prompt before it is promoted.
            label = os.environ.get("LANGFUSE_PROMPT_LABEL", "production")
            prompt = client.get_prompt(name, type="chat", label=label, fallback=fallback,
                                       fetch_timeout_seconds=3, max_retries=1)
            if not prompt.is_fallback:
                return prompt.get_langchain_prompt(), prompt, f"{name}@langfuse-v{prompt.version}"
        except Exception:
            pass
    messages = [(item["role"], re.sub(r"{{\s*(\w+)\s*}}", r"{\1}", item["content"])) for item in fallback]
    return messages, None, f"{name}@{local_version}"


async def flush_async() -> None:
    """Export pending traces without blocking the event loop.

    The Langfuse flush waits on network export. Called inline in a request it stalled every other
    request on the instance: the load test before this change topped out near 0.65 trips per second.
    The request still awaits it, so Cloud Run keeps CPU allocated until the traces are sent.
    """
    await asyncio.to_thread(flush)


def flush() -> None:
    client = langfuse_client()
    if client is not None:
        try:
            client.flush()
        except Exception:
            pass


async def record_explanation_fallback(config: RunnableConfig, attempts: int, violation_count: int) -> None:
    """Add a child run to the planning trace through its LangChain callbacks."""
    metadata = {**config.get("metadata", {}), "source": "template", "attempts": attempts,
                "violation_count": violation_count}
    try:
        await RunnableLambda(lambda _value: None).ainvoke(
            None, config={**config, "run_name": "explanation_fallback", "metadata": metadata})
    except Exception:
        pass  # An observability failure cannot change the computed plan.


# The only fields an unmet-request record may carry: never traveler text, names, or identifiers.
UNMET_FIELDS = ("kind", "strength", "stage", "blocked", "accepted")


async def record_unmet_requests(config: RunnableConfig, records: list[dict[str, Any]]) -> None:
    """One `unmet_request` observation per new or newly accepted item, in the intake trace."""
    for record in records:
        metadata = {**config.get("metadata", {}), **{key: record[key] for key in UNMET_FIELDS}}
        try:
            await RunnableLambda(lambda _value: None).ainvoke(
                None, config={**config, "run_name": "unmet_request", "metadata": metadata})
        except Exception:
            pass  # Observability never changes the conversation.


async def record_clarify_outcome(config: RunnableConfig, outcome: str, issues: list[str] | None = None) -> None:
    """A `clarify_reply` observation with the outcome category only ("ok", "rejected", "timeout", ...) and the
    fixed issue codes asked, so the nightly report can count conversations asked the same thing again."""
    metadata = {**config.get("metadata", {}), "outcome": outcome.split(":")[0].strip(),
                "issues": ",".join(issues or []),
                # The conversation id as a plain key: the public API may not keep langfuse_* keys in metadata.
                "conversation": config.get("metadata", {}).get("langfuse_session_id", "")}
    try:
        await RunnableLambda(lambda _value: None).ainvoke(
            None, config={**config, "run_name": "clarify_reply", "metadata": metadata})
    except Exception:
        pass


async def record_run_usage(config: RunnableConfig, usage: dict[str, Any]) -> None:
    """A `run_usage` observation in the request's Langfuse session, beside its planning trace."""
    metadata = {**config.get("metadata", {}), **{f"usage_{key}": value for key, value in usage.items()}}
    try:
        await RunnableLambda(lambda _value: usage).ainvoke(
            None, config={**config, "run_name": "run_usage", "metadata": metadata})
    except Exception:
        pass  # A trace-store failure cannot change the plan or relax spending limits.


FEEDBACK_REVIEW_DATASET = "plan-feedback-review"


def queue_for_review(saved) -> bool:
    """Put a plan the traveler rated "not helpful" into the Langfuse review dataset (online feedback loop).

    The item holds the confirmed request and the plan as delivered, and links to the run by session
    and trace. The traveler's note stays only on the rating score: it is traveler text, so it is not
    copied into a dataset that may later feed the regression set. A reviewer promotes useful items
    with scripts.promote_feedback.
    """
    client = langfuse_client()
    if client is None:
        return False
    try:
        try:
            client.create_dataset(name=FEEDBACK_REVIEW_DATASET,
                                  description="Plans rated not helpful in production, awaiting review")
        except Exception:
            pass  # The dataset already exists.
        result = saved.result
        client.create_dataset_item(
            dataset_name=FEEDBACK_REVIEW_DATASET, id=f"feedback-{saved.plan_version_id}",
            input={"request": saved.request.model_dump(mode="json"), "plan": result.model_dump(mode="json")},
            metadata={"plan_version_id": saved.plan_version_id, "session_id": saved.request_id,
                      "planner_trace_id": result.trace_id, "execution_mode": result.execution_mode,
                      "explanation_source": result.explanation.source if result.explanation else None})
        client.flush()
        return True
    except Exception:
        return False


def record_plan_rating(request_id: str, plan_version_id: str, helpful: bool, note: str | None) -> bool:
    """Record a plan rating as a Langfuse score on the request's session; False when tracing is off."""
    client = langfuse_client()
    if client is None:
        return False
    try:
        client.create_score(name="plan_helpful", value=1.0 if helpful else 0.0, data_type="BOOLEAN",
                            session_id=request_id, comment=note, metadata={"plan_version_id": plan_version_id})
        client.flush()
        return True
    except Exception:
        return False
