"""Fail-closed spending limits shared by provider and model calls.

One daily counter in micro-USD covers both provider searches and model tokens, so
neither can starve the other. Counters are atomic Redis increments with expiry.
Paid provider calls also require an operator-created ledger key: if Redis loses
its data, the key disappears and live calls stop until an operator re-initializes
the ledger, instead of silently reopening the day's allowance.
"""
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal

from redis.asyncio import Redis

LEDGER_KEY = "spend:ledger"
FORCE_FIXTURE_KEY = "ops:force_fixture"
MICROS = Decimal(1_000_000)
DAY_TTL = 3 * 24 * 3600
RUN_TTL = 24 * 3600
MONTH_TTL = 40 * 24 * 3600

# KEYS: ledger, day spend (micro-USD), day provider calls, run calls, run model tokens, month provider calls
# ARGV: cost micros, run max, day max calls (0 = no call limit), day hard micros, run max tokens (0 = none)
RESERVE = """
if KEYS[1] ~= '' and redis.call('EXISTS', KEYS[1]) == 0 then return 'NO_LEDGER' end
if tonumber(redis.call('GET', KEYS[4]) or '0') >= tonumber(ARGV[2]) then return 'RUN_LIMIT' end
if tonumber(ARGV[5]) > 0 and tonumber(redis.call('GET', KEYS[5]) or '0') >= tonumber(ARGV[5]) then
  return 'RUN_TOKEN_LIMIT'
end
if tonumber(ARGV[3]) > 0 and tonumber(redis.call('GET', KEYS[3]) or '0') >= tonumber(ARGV[3]) then
  return 'DAILY_CALL_LIMIT'
end
if tonumber(redis.call('GET', KEYS[2]) or '0') + tonumber(ARGV[1]) > tonumber(ARGV[4]) then
  return 'DAILY_SPEND_LIMIT'
end
redis.call('INCRBY', KEYS[2], ARGV[1])
redis.call('EXPIRE', KEYS[2], 259200)
if tonumber(ARGV[3]) > 0 then
  redis.call('INCR', KEYS[3])
  redis.call('EXPIRE', KEYS[3], 259200)
  redis.call('INCR', KEYS[6])
  redis.call('EXPIRE', KEYS[6], 3456000)
end
redis.call('INCR', KEYS[4])
redis.call('EXPIRE', KEYS[4], 86400)
return 'OK'
"""


# Standard-tier USD per million input/output tokens, from https://ai.google.dev/gemini-api/docs/pricing
# (checked 2026-10-07; Gemini 3.8 Flash is at its introductory rate through 2026-12-31).
MODEL_PRICES = {
    "google_genai:gemini-3.8-flash": (Decimal("0.75"), Decimal("3.75")),
    "google_genai:gemini-3.5-flash-lite": (Decimal("0.30"), Decimal("2.50")),
    "google_genai:gemini-2.5-flash": (Decimal("0.30"), Decimal("2.50")),  # output includes thinking tokens
    "google_genai:gemini-3.1-flash-lite": (Decimal("0.25"), Decimal("1.50")),
    # SiliconFlow list prices from https://www.siliconflow.com/models (checked 2026-10-08).
    "siliconflow:deepseek-ai/DeepSeek-V4-Flash": (Decimal("0.13"), Decimal("0.28")),
    "siliconflow:Qwen/Qwen3-30B-A3B-Instruct-2507": (Decimal("0.09"), Decimal("0.30")),
    # OpenAI standard prices from https://developers.openai.com/api/docs/models (checked 2026-10-08).
    "openai:gpt-5.4-mini": (Decimal("0.75"), Decimal("4.50")),
    "openai:gpt-5.4-nano": (Decimal("0.20"), Decimal("1.25")),
    "openai:gpt-4.1-mini": (Decimal("0.40"), Decimal("1.60")),
    # Anthropic list prices from https://platform.claude.com/docs/en/about-claude/pricing (checked 2026-10-15;
    # Haiku 5.5 for prompts up to 100,000 tokens).
    "anthropic:claude-haiku-5-5": (Decimal("0.10"), Decimal("0.50")),
    "anthropic:claude-sonnet-5-5": (Decimal("2.00"), Decimal("10.00")),
}


def _decimal_env(name: str, default: str) -> Decimal:
    return Decimal(os.environ.get(name, default))


@dataclass(frozen=True)
class Limits:
    # A fixed-date run makes at most 4 searches (2 destinations x flight + hotel); a flexible-date run
    # makes at most 8 (4 start dates x flight + hotel, one destination). See docs/decisions.md.
    run_provider_calls: int = 8
    run_model_calls: int = 10
    # Tokens are counted after each call, so a run stops at the first call that starts at or past this.
    run_model_tokens: int = 40_000
    daily_provider_calls: int = 40
    daily_soft_usd: Decimal = Decimal("1.00")
    daily_hard_usd: Decimal = Decimal("2.00")
    # Estimates for accounting; actual billing is reconciled from provider dashboards.
    provider_call_usd: Decimal = Decimal("0.015")
    model_input_usd_per_mtok: Decimal = Decimal("0.30")
    model_output_usd_per_mtok: Decimal = Decimal("2.50")

    @classmethod
    def from_env(cls) -> "Limits":
        return cls(
            run_provider_calls=int(os.environ.get("LIMIT_RUN_PROVIDER_CALLS", 8)),
            run_model_calls=int(os.environ.get("LIMIT_RUN_MODEL_CALLS", 10)),
            run_model_tokens=int(os.environ.get("LIMIT_RUN_MODEL_TOKENS", 40_000)),
            daily_provider_calls=int(os.environ.get("LIMIT_DAILY_PROVIDER_CALLS", 40)),
            daily_soft_usd=_decimal_env("LIMIT_DAILY_SOFT_USD", "1.00"),
            daily_hard_usd=_decimal_env("LIMIT_DAILY_HARD_USD", "2.00"),
            provider_call_usd=_decimal_env("COST_PROVIDER_CALL_USD", "0.015"),
            model_input_usd_per_mtok=_decimal_env("COST_MODEL_INPUT_USD_PER_MTOK", "0.30"),
            model_output_usd_per_mtok=_decimal_env("COST_MODEL_OUTPUT_USD_PER_MTOK", "2.50"),
        )

    def model_cost(self, input_tokens: int | None, output_tokens: int | None, model: str | None = None) -> Decimal:
        """Estimated USD; unknown models use the configured default rates."""
        rate_in, rate_out = MODEL_PRICES.get(model or "", (self.model_input_usd_per_mtok,
                                                            self.model_output_usd_per_mtok))
        return ((input_tokens or 0) * rate_in + (output_tokens or 0) * rate_out) / MICROS


def _day() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def _run_key(request_id: str, name: str) -> str:
    return f"spend:run:{request_id}:{name}"


class SpendGuard:
    def __init__(self, redis: Redis, limits: Limits | None = None):
        self.redis = redis
        self.limits = limits or Limits.from_env()

    async def _reserve(self, kind: str, request_id: str, cost: Decimal, run_max: int,
                       daily_calls: int, require_ledger: bool, run_max_tokens: int = 0) -> str:
        day = _day()
        keys = [LEDGER_KEY if require_ledger else "", f"spend:day:{day}:usd_micros",
                f"spend:day:{day}:provider_calls", _run_key(request_id, f"{kind}_calls"),
                _run_key(request_id, "model_tokens"), f"spend:month:{_month()}:provider_calls"]
        try:
            outcome = await self.redis.eval(RESERVE, 6, *keys, int(cost * MICROS), run_max, daily_calls,
                                            int(self.limits.daily_hard_usd * MICROS), run_max_tokens)
        except Exception:
            return "COUNTER_UNAVAILABLE"  # Fail closed: no counter, no paid call.
        return outcome.decode() if isinstance(outcome, bytes) else str(outcome)

    async def reserve_provider_call(self, request_id: str) -> str:
        """'OK' when one paid search may run for this request; otherwise the limit that stopped it."""
        return await self._reserve("provider", request_id, self.limits.provider_call_usd,
                                   self.limits.run_provider_calls, self.limits.daily_provider_calls, True)

    async def reserve_model_call(self, request_id: str) -> str:
        """Counts the call; its token cost is added afterwards by `record_model_cost`."""
        return await self._reserve("model", request_id, Decimal("0"), self.limits.run_model_calls, 0, False,
                                   self.limits.run_model_tokens)

    async def record_model_cost(self, input_tokens: int | None, output_tokens: int | None,
                                model: str | None = None, request_id: str | None = None) -> Decimal:
        cost = self.limits.model_cost(input_tokens, output_tokens, model)
        try:
            key = f"spend:day:{_day()}:usd_micros"
            async with self.redis.pipeline(transaction=True) as pipe:
                pipe.incrby(key, int(cost * MICROS))
                pipe.expire(key, DAY_TTL)
                if request_id:
                    for name, amount in (("model_tokens", (input_tokens or 0) + (output_tokens or 0)),
                                         ("model_usd_micros", int(cost * MICROS))):
                        pipe.incrby(_run_key(request_id, name), amount)
                        pipe.expire(_run_key(request_id, name), RUN_TTL)
                await pipe.execute()
        except Exception:
            pass  # The call already happened; the next reservation fails closed if Redis is gone.
        return cost

    async def state(self) -> tuple[str, str | None]:
        """('normal' | 'degraded' | 'refusing', reason) for choosing a run's execution mode."""
        try:
            if await self.redis.exists(FORCE_FIXTURE_KEY):
                return "degraded", "OPERATOR_FIXTURE_ONLY"
            if not await self.redis.exists(LEDGER_KEY):
                return "degraded", "SPEND_LEDGER_MISSING"
            spent = Decimal(int(await self.redis.get(f"spend:day:{_day()}:usd_micros") or 0)) / MICROS
        except Exception:
            return "degraded", "COUNTER_UNAVAILABLE"
        if spent >= self.limits.daily_hard_usd:
            return "refusing", "DAILY_SPEND_LIMIT"
        if spent >= self.limits.daily_soft_usd:
            return "degraded", "DAILY_SOFT_LIMIT"
        return "normal", None

    async def run_usage(self, request_id: str) -> dict:
        """Calls, tokens, and estimated cost counted for one request across intake and planning.

        Costs are estimates from configured prices until reconciled with provider billing.
        """
        names = ("provider_calls", "model_calls", "model_tokens", "model_usd_micros")
        try:
            values = await self.redis.mget(*(_run_key(request_id, name) for name in names))
        except Exception:
            return {"counters": "unavailable"}
        provider_calls, model_calls, tokens, model_micros = (int(value or 0) for value in values)
        provider_cost = self.limits.provider_call_usd * provider_calls
        model_cost = Decimal(model_micros) / MICROS
        return {"provider_calls": provider_calls, "model_calls": model_calls, "model_tokens": tokens,
                "estimated_provider_cost_usd": str(provider_cost), "estimated_model_cost_usd": str(model_cost),
                "estimated_total_cost_usd": str(provider_cost + model_cost), "cost_status": "estimated"}

    async def month_provider_calls(self, month: str | None = None) -> int:
        return int(await self.redis.get(f"spend:month:{month or _month()}:provider_calls") or 0)

    async def usage(self) -> dict:
        day = _day()
        spent, calls = await self.redis.mget(f"spend:day:{day}:usd_micros", f"spend:day:{day}:provider_calls")
        return {"day": day, "estimated_spend_usd": str(Decimal(int(spent or 0)) / MICROS),
                "provider_calls": int(calls or 0), "ledger": bool(await self.redis.exists(LEDGER_KEY)),
                "force_fixture": bool(await self.redis.exists(FORCE_FIXTURE_KEY))}
