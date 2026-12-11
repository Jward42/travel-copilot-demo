from types import SimpleNamespace

from fastapi.testclient import TestClient

from services.planner.app import api
from services.common.contracts import ProgressEvent
from services.planner.app.progress import parse_last_event_id, sse_frame


def test_last_event_id_resumes_after_the_sequence_the_client_saw():
    assert parse_last_event_id("4") == 4
    assert parse_last_event_id(" 12 ") == 12


def test_missing_or_malformed_last_event_id_replays_from_the_start():
    assert parse_last_event_id(None) == 0
    assert parse_last_event_id("") == 0
    assert parse_last_event_id("1700000000000-0") == 0
    assert parse_last_event_id("-3") == 0


def test_sse_frame_uses_the_sequence_as_event_id():
    progress = ProgressEvent(schema_version=2, request_id="r1", sequence=3, kind="stage",
                             stage="retrieving", status="running", message="Retrieving.")
    frame = sse_frame(progress)
    assert frame.startswith("id: 3\nevent: stage\ndata: {")
    assert frame.endswith("\n\n")
    assert ProgressEvent.model_validate_json(frame.split("data: ", 1)[1]) == progress


def test_an_expired_stream_answers_204_so_the_browser_stops_reconnecting():
    async def pending(_):
        return "awaiting_confirmation", None

    async def no(_):
        return False

    api._runner = SimpleNamespace(store=SimpleNamespace(request_outcome=pending), progress=SimpleNamespace(exists=no))
    response = TestClient(api.app).get("/requests/r1/events", headers={"Last-Event-ID": "5"})
    assert response.status_code == 204


def test_saved_plan_is_delivered_when_redis_stream_is_missing():
    from tests.test_explain import plan

    saved = plan()

    async def completed(_):
        return "completed", saved

    async def no(_):
        return False

    api._runner = SimpleNamespace(store=SimpleNamespace(request_outcome=completed),
                                  progress=SimpleNamespace(exists=no))
    response = TestClient(api.app).get("/requests/r1/events", headers={"Last-Event-ID": "5"})
    assert response.status_code == 200
    assert response.text.startswith("id: 6\nevent: result\n")
    assert '"plan_version_id":"p"' in response.text


def test_failed_request_recovers_its_specific_reason_when_redis_is_missing():
    async def failed(_):
        return "failed", None

    async def failure(_):
        return "REQUIRED_EVIDENCE_MISSING", "No flight or lodging evidence was available."

    async def no(_):
        return False

    api._runner = SimpleNamespace(store=SimpleNamespace(request_outcome=failed, request_failure=failure),
                                  progress=SimpleNamespace(exists=no))
    response = TestClient(api.app).get("/requests/r1/events")
    assert response.status_code == 200 and "event: error" in response.text
    assert '"error_code":"REQUIRED_EVIDENCE_MISSING"' in response.text
    assert "No flight or lodging evidence was available." in response.text


def test_open_stream_recovers_saved_plan_after_terminal_event_is_lost(monkeypatch):
    from tests.test_explain import plan

    saved = plan()

    async def completed(_):
        return "completed", saved

    async def yes(_):
        return True

    async def empty(*_args, **_kwargs):
        return []

    monkeypatch.setattr(api, "KEEPALIVE_MS", 1)
    api._runner = SimpleNamespace(store=SimpleNamespace(request_outcome=completed),
                                  progress=SimpleNamespace(exists=yes, read_after=empty))
    response = TestClient(api.app).get("/requests/r1/events")
    assert response.status_code == 200 and "event: result" in response.text


def test_progress_reads_fall_back_to_polling_when_blocking_xread_is_rejected():
    import asyncio

    from redis.exceptions import ResponseError

    from services.planner.app.progress import ProgressLog

    event = ProgressEvent(schema_version=2, request_id="r1", sequence=1, kind="stage", stage="retrieving",
                          status="running", message="Retrieving.")

    class NoBlockRedis:
        def __init__(self):
            self.calls = []

        async def xread(self, streams, block=None):
            self.calls.append(block)
            if block is not None:
                raise ResponseError("blocking commands are not supported")
            return [(b"progress:r1", [(b"1-0", {b"event": event.model_dump_json().encode()})])]

    redis = NoBlockRedis()
    log = ProgressLog(redis)
    assert asyncio.run(log.read_after("r1", 0, block_ms=1000)) == [event]
    assert asyncio.run(log.read_after("r1", 0, block_ms=1000)) == [event]
    assert redis.calls == [1000, None, None] and log.blocking is False
