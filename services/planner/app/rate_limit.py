"""Per-address request limit, checked before any endpoint that can call a model or provider.

A fixed-window Redis counter keyed by a hash of the client address, so raw IP
addresses are not stored. It fails open when Redis is unavailable: model and
provider reservations in `SpendGuard` still fail closed, so spend stays bounded.
"""
import hashlib
import os
import time
from dataclasses import dataclass

from redis.asyncio import Redis
from starlette.requests import Request


@dataclass(frozen=True)
class RateLimit:
    requests: int = 40
    window_seconds: int = 600
    # Proxies that append the client address to X-Forwarded-For; Cloud Run's front end is one.
    trusted_proxy_hops: int = 0

    @classmethod
    def from_env(cls) -> "RateLimit":
        return cls(requests=int(os.environ.get("RATE_LIMIT_REQUESTS", 40)),
                   window_seconds=int(os.environ.get("RATE_LIMIT_WINDOW_SECONDS", 600)),
                   trusted_proxy_hops=int(os.environ.get("RATE_LIMIT_TRUSTED_PROXY_HOPS", 0)))


def client_address(request: Request, trusted_proxy_hops: int) -> str:
    """The address the nearest trusted proxy saw; entries a client wrote itself are never used."""
    forwarded = [item.strip() for item in request.headers.get("x-forwarded-for", "").split(",") if item.strip()]
    if trusted_proxy_hops > 0 and len(forwarded) >= trusted_proxy_hops:
        return forwarded[-trusted_proxy_hops]
    return request.client.host if request.client else "unknown"


async def retry_after(redis: Redis, address: str, limit: RateLimit, now: float | None = None) -> int | None:
    """Seconds until this address may try again, or None when the request is allowed."""
    now = time.time() if now is None else now
    window = int(now) // limit.window_seconds
    digest = hashlib.sha256(address.encode()).hexdigest()[:16]
    key = f"rate:{digest}:{window}"
    try:
        count = await redis.incr(key)
        if count == 1:
            await redis.expire(key, limit.window_seconds)
    except Exception:
        return None
    if count <= limit.requests:
        return None
    return max(1, limit.window_seconds - int(now) % limit.window_seconds)
