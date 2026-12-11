"""Publish the bundled prompts as Langfuse prompt versions, and promote reviewed ones.

The Planner fetches the `production` label at runtime and falls back to the bundled
copy when Langfuse is unavailable. After changing a prompt in model_port.py, publish
it as a candidate, score it with the evals, then promote it:

    uv run --no-sync python -m scripts.push_prompts --only plan-explanation --label candidate
    LANGFUSE_PROMPT_LABEL=candidate uv run --no-sync python -m scripts.run_explanation_eval ...
    uv run --no-sync python -m scripts.push_prompts --only plan-explanation --promote

Publishing straight to production (no --label) remains available for unchanged workflows.
"""
import argparse

from services.planner.app.model_port import (
    CLARIFY_PROMPT, CLARIFY_PROMPT_NAME, EXPLANATION_PROMPT, EXPLANATION_PROMPT_NAME, EXTRACTION_PROMPT,
    EXTRACTION_PROMPT_NAME, SUGGESTION_PROMPT, SUGGESTION_PROMPT_NAME,
)
from services.planner.app.observability import flush, langfuse_client


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=[EXTRACTION_PROMPT_NAME, SUGGESTION_PROMPT_NAME,
                                            EXPLANATION_PROMPT_NAME, CLARIFY_PROMPT_NAME],
                        help="Publish just one prompt, leaving the others' production labels untouched")
    parser.add_argument("--label", default="production", help="label for a newly published version")
    parser.add_argument("--promote", action="store_true",
                        help="move `production` to the version currently labeled `candidate` instead of publishing")
    args = parser.parse_args()
    client = langfuse_client()
    if client is None:
        raise SystemExit("Langfuse is not configured: set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY")
    prompts = ((EXTRACTION_PROMPT_NAME, EXTRACTION_PROMPT),
               (SUGGESTION_PROMPT_NAME, SUGGESTION_PROMPT),
               (EXPLANATION_PROMPT_NAME, EXPLANATION_PROMPT),
               (CLARIFY_PROMPT_NAME, CLARIFY_PROMPT))
    for name, messages in prompts:
        if args.only and name != args.only:
            continue
        if args.promote:
            try:
                candidate = client.get_prompt(name, type="chat", label="candidate", cache_ttl_seconds=0)
            except Exception:
                print(f"{name} has no candidate version")
                continue
            client.update_prompt(name=name, version=candidate.version, new_labels=["production"])
            print(f"{name} version {candidate.version} promoted to production")
            continue
        try:
            current = client.get_prompt(name, type="chat", label=args.label, cache_ttl_seconds=0)
        except Exception:
            current = None  # Not published yet.
        # Stored messages carry an extra `type` field; compare only role and content.
        stored = [{"role": item["role"], "content": item["content"]} for item in current.prompt] if current else None
        if stored == messages:
            print(f"{name} unchanged at version {current.version}")
            continue
        prompt = client.create_prompt(name=name, prompt=messages, type="chat", labels=[args.label],
                                      commit_message=f"Sync bundled {name} prompt")
        print(f"{name} version {prompt.version} labeled {args.label}")
    flush()


if __name__ == "__main__":
    main()
