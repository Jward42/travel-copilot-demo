import json
import logging
import sys
from datetime import datetime, timezone


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(message)s", force=True)


def event(service: str, node: str, request_id: str, trace_id: str, **fields: object) -> None:
    logging.info(json.dumps({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "service": service,
        "node": node,
        "request_id": request_id,
        "trace_id": trace_id,
        **fields,
    }, sort_keys=True))
