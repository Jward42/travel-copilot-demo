"""Per-request progress events in Redis Streams, replayable from an SSE Last-Event-ID.

Stream entry IDs are `<sequence>-0`, so the SSE `id:` field is the event sequence
and a reconnecting client resumes after the last sequence it saw, on any Planner
instance. The stream is a delivery buffer with a time-to-live; PostgreSQL holds
the authoritative request status and plan versions.
"""
import asyncio

from redis.asyncio import Redis
from redis.exceptions import ResponseError

from services.common.contracts import ProgressEvent

STREAM_TTL_SECONDS = 24 * 60 * 60
POLL_SECONDS = 0.5


def parse_last_event_id(value: str | None) -> int:
    """Return the last sequence a client saw; a missing or malformed header replays from the start."""
    if value is None:
        return 0
    try:
        sequence = int(value.strip())
    except ValueError:
        return 0
    return max(sequence, 0)


def sse_frame(progress: ProgressEvent) -> str:
    return f"id: {progress.sequence}\nevent: {progress.kind}\ndata: {progress.model_dump_json()}\n\n"


class ProgressLog:
    def __init__(self, redis: Redis, ttl_seconds: int = STREAM_TTL_SECONDS):
        self.redis = redis
        self.ttl_seconds = ttl_seconds
        self.blocking = True  # Switches to polling if the server rejects XREAD BLOCK.

    @staticmethod
    def _stream(request_id: str) -> str:
        return f"progress:{request_id}"

    async def emit(self, request_id: str, kind: str, stage: str | None, status: str, message: str,
                   result=None, error_code: str | None = None) -> ProgressEvent:
        # One run writes a request's events, so INCR order matches XADD order.
        sequence = await self.redis.incr(f"{self._stream(request_id)}:seq")
        progress = ProgressEvent.model_validate({
            "schema_version": 2, "request_id": request_id, "sequence": sequence, "kind": kind,
            "stage": stage, "status": status, "message": message, "result": result,
            "error_code": error_code,
        })
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.xadd(self._stream(request_id), {"event": progress.model_dump_json()}, id=f"{sequence}-0")
            pipe.expire(self._stream(request_id), self.ttl_seconds)
            pipe.expire(f"{self._stream(request_id)}:seq", self.ttl_seconds)
            await pipe.execute()
        return progress

    async def read_after(self, request_id: str, sequence: int, block_ms: int) -> list[ProgressEvent]:
        """Events after `sequence`, waiting up to `block_ms` when none are available yet.

        Some hosted Redis services reject blocking XREAD; the log then polls every
        POLL_SECONDS instead, which only adds that much delay to each event.
        """
        streams = {self._stream(request_id): f"{sequence}-0"}
        if self.blocking:
            try:
                return self._events(await self.redis.xread(streams, block=block_ms))
            except ResponseError:
                self.blocking = False
        deadline = asyncio.get_running_loop().time() + block_ms / 1000
        while True:
            events = self._events(await self.redis.xread(streams))
            if events or asyncio.get_running_loop().time() >= deadline:
                return events
            await asyncio.sleep(POLL_SECONDS)

    @staticmethod
    def _events(response) -> list[ProgressEvent]:
        if not response:
            return []
        _, entries = response[0]
        return [ProgressEvent.model_validate_json(fields[b"event"]) for _, fields in entries]

    async def exists(self, request_id: str) -> bool:
        """False once the stream's time-to-live has expired, so a replay does not wait forever."""
        return bool(await self.redis.exists(self._stream(request_id)))

    async def ping(self) -> None:
        await self.redis.ping()
