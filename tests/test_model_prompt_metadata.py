"""Prompt provenance must reach the model generation, including bundled prompts."""
import asyncio
from datetime import date

import pytest
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from services.common.contracts import DraftFields
from services.planner.app import model_port


class ToolChatModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class RecordingCallback(AsyncCallbackHandler):
    def __init__(self):
        self.generations = []

    async def on_chat_model_start(self, serialized, messages, *, metadata=None, **kwargs):
        self.generations.append(metadata or {})


@pytest.mark.parametrize("purpose", ["extract", "explain", "suggest"])
@pytest.mark.parametrize("managed", [True, False])
def test_generation_receives_prompt_provenance(monkeypatch, purpose, managed):
    prompt = object() if managed else None
    version = f"{purpose}@{'langfuse-v3' if managed else 'local-2'}"
    monkeypatch.setattr(model_port, "managed_prompt", lambda *_: ([("user", "Synthetic trip")], prompt, version))
    response = AIMessage(content="A checked explanation.")
    if purpose != "explain":
        response = AIMessage(content="", tool_calls=[{
            "name": "ExtractionResult" if purpose == "extract" else "SuggestionResult",
            "args": {"origin": "SFO"} if purpose == "extract" else {"suggestions": []},
            "id": "synthetic-call",
        }])
    chat = ToolChatModel(responses=[response])
    port = model_port.ModelPort("test:model", fallback_model=None)
    monkeypatch.setattr(port, "_chat_model", lambda _: chat)
    callback = RecordingCallback()
    config = {"callbacks": [callback], "metadata": {"langfuse_session_id": "prompt-test"}}

    async def invoke():
        if purpose == "extract":
            return await port.extract(message="Synthetic trip", today=date(2026, 10, 1),
                                      draft=DraftFields(), config=config)
        if purpose == "suggest":
            return await port.suggest(draft=DraftFields(), config=config)
        return await port.explain(facts={}, violations=[], config=config)

    result = asyncio.run(invoke())
    assert result.prompt_version == version
    assert len(callback.generations) == 1
    metadata = callback.generations[0]
    assert metadata["prompt_version"] == version
    assert metadata["langfuse_session_id"] == "prompt-test"
    if managed:
        assert metadata["langfuse_prompt"] is prompt
    else:
        assert "langfuse_prompt" not in metadata
    assert config["metadata"] == {"langfuse_session_id": "prompt-test"}
