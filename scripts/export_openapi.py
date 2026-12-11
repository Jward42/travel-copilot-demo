"""Export the authoritative FastAPI/Pydantic contract for the web client."""

import json
from pathlib import Path

from services.planner.app.api import app


def main() -> None:
    schema = app.openapi()
    stream_content = schema["paths"]["/requests/{request_id}/events"]["get"]["responses"]["200"]["content"]
    stream_content["text/event-stream"] = stream_content.pop("application/json")
    output = Path("packages/contracts/openapi.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")
    print(output)


if __name__ == "__main__":
    main()
