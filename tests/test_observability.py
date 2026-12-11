from services.planner.app.observability import REDACTED, langfuse_client, managed_prompt, mask_traveler_text


def test_mask_redacts_traveler_text_but_keeps_system_prompt_and_fields():
    data = {
        "pending_message": "My partner and I leave SFO on April 12",
        "messages": [[
            {"role": "system", "content": "Today is 2026-10-01."},
            {"role": "user", "content": "My partner and I leave SFO on April 12"},
        ]],
        "draft": {"origin": "SFO", "adults": 2},
    }
    masked = mask_traveler_text(data=data)
    assert masked["pending_message"] == REDACTED
    assert masked["messages"][0][0]["content"] == "Today is 2026-10-01."
    assert masked["messages"][0][1]["content"] == REDACTED
    assert masked["draft"] == {"origin": "SFO", "adults": 2}


def test_local_prompt_fallback_converts_variables(monkeypatch):
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    langfuse_client.cache_clear()
    try:
        messages, prompt, version = managed_prompt(
            "example", [{"role": "user", "content": "Hi {{ name }}"}], "local-1")
    finally:
        langfuse_client.cache_clear()
    assert messages == [("user", "Hi {name}")] and prompt is None and version == "example@local-1"
