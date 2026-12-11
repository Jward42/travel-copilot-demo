"""Tests never export traces or fetch managed prompts.

`observability` loads `.env` on import, so a developer's real Langfuse keys would
otherwise send test runs to the shared project. `load_env` never overrides a value
that is already set, so this switch wins.
"""
import os

os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
