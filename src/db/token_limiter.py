"""Daily LLM token budget per user, plus one global cap, stored in Redis.

Keys (UTC day, 48 hour TTL so yesterday's keys clean themselves up):
  fa:tokens:user:{user_id}:{YYYY-MM-DD}   tokens this user used today
  fa:tokens:global:{YYYY-MM-DD}           tokens all users used today

check_budget(user_id) runs before a turn. record_usage(...) runs after it.
The check happens before the turn and the count after, so one turn can go past
the limit. The next turn is then blocked.

Environment:
  REDIS_URL                  redis:// or rediss:// (TLS, for Upstash / Railway).
  USER_DAILY_TOKEN_LIMIT     default 50000.
  GLOBAL_DAILY_TOKEN_LIMIT   default 1000000. 0 blocks every turn (kill switch).
  RATE_LIMIT_FAIL_MODE       "closed" (default) blocks turns when Redis fails;
                             "open" lets them through.
  RATE_LIMIT_REQUIRE_REDIS   "true" blocks every turn when REDIS_URL is unset
                             (set in the Dockerfile, so a deploy without Redis
                             cannot run uncapped). Default false: local dev with
                             no REDIS_URL skips the limiter and logs a warning.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)

DEFAULT_USER_DAILY_TOKEN_LIMIT = 50_000
DEFAULT_GLOBAL_DAILY_TOKEN_LIMIT = 1_000_000
KEY_TTL_SECONDS = 48 * 3600
KEY_PREFIX = "fa:tokens"

# Reasons check_budget can return.
REASON_OK = "ok"
REASON_USER_LIMIT = "user_limit"
REASON_GLOBAL_LIMIT = "global_limit"
REASON_UNAVAILABLE = "limiter_unavailable"  # Redis error, fail mode closed
REASON_FAIL_OPEN = "limiter_unavailable_fail_open"  # Redis error, fail mode open
REASON_UNCONFIGURED = "limiter_unconfigured"  # no REDIS_URL, Redis required
REASON_DISABLED = "disabled"  # no REDIS_URL, local dev


class BudgetStatus(NamedTuple):
    """Result of check_budget. Unpacks as (allowed, used, limit, remaining, reset_utc, reason)."""

    allowed: bool
    used: int
    limit: int
    remaining: int
    reset_utc: datetime
    reason: str


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def _env_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("%s=%r is not an integer; using %d.", name, raw, default)
        return default
    if value < 0:
        logger.warning("%s=%d is negative; using %d.", name, value, default)
        return default
    return value


def user_daily_limit() -> int:
    return _env_int("USER_DAILY_TOKEN_LIMIT", DEFAULT_USER_DAILY_TOKEN_LIMIT)


def global_daily_limit() -> int:
    return _env_int("GLOBAL_DAILY_TOKEN_LIMIT", DEFAULT_GLOBAL_DAILY_TOKEN_LIMIT)


def _redis_url() -> str:
    return (os.getenv("REDIS_URL") or "").strip()


def _fail_open() -> bool:
    return (os.getenv("RATE_LIMIT_FAIL_MODE") or "closed").strip().lower() == "open"


def _redis_required() -> bool:
    return (os.getenv("RATE_LIMIT_REQUIRE_REDIS") or "").strip().lower() in {"1", "true", "yes"}


# ---------------------------------------------------------------------------
# Keys and time
# ---------------------------------------------------------------------------

def _now(now: datetime | None) -> datetime:
    return (now or datetime.now(tz=timezone.utc)).astimezone(timezone.utc)


def _day(now: datetime) -> str:
    return now.strftime("%Y-%m-%d")


def next_reset_utc(now: datetime | None = None) -> datetime:
    """Next UTC midnight, when today's counters stop applying."""
    current = _now(now)
    midnight = current.replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight + timedelta(days=1)


def user_key(user_id: str, now: datetime | None = None) -> str:
    return f"{KEY_PREFIX}:user:{user_id}:{_day(_now(now))}"


def global_key(now: datetime | None = None) -> str:
    return f"{KEY_PREFIX}:global:{_day(_now(now))}"


# ---------------------------------------------------------------------------
# Redis client
# ---------------------------------------------------------------------------

_client: Any | None = None
_client_url: str | None = None
_warned_disabled = False


def _make_client(url: str) -> Any:
    """One client per URL. rediss:// turns on TLS by itself in redis-py."""
    import redis

    return redis.Redis.from_url(
        url,
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
        health_check_interval=30,
    )


def _get_client() -> Any | None:
    """Cached Redis client, or None when REDIS_URL is unset."""
    global _client, _client_url
    url = _redis_url()
    if not url:
        return None
    if _client is None or _client_url != url:
        _client = _make_client(url)
        _client_url = url
    return _client


def reset_client_cache() -> None:
    """Forget the cached client (tests, or after changing REDIS_URL)."""
    global _client, _client_url, _warned_disabled
    _client = None
    _client_url = None
    _warned_disabled = False


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def check_budget(user_id: str, *, now: datetime | None = None) -> BudgetStatus:
    """May this user start a turn now?

    used / limit / remaining are this user's numbers. reason says why a turn
    is blocked (user_limit, global_limit, limiter_unavailable, ...).
    """
    global _warned_disabled
    current = _now(now)
    limit = user_daily_limit()
    reset = next_reset_utc(current)

    client = _get_client()
    if client is None:
        if _redis_required():
            logger.error("REDIS_URL is unset and RATE_LIMIT_REQUIRE_REDIS is on; blocking turn.")
            return BudgetStatus(False, 0, limit, 0, reset, REASON_UNCONFIGURED)
        if not _warned_disabled:
            logger.warning("REDIS_URL is unset; token rate limiting is OFF (local dev).")
            _warned_disabled = True
        return BudgetStatus(True, 0, limit, limit, reset, REASON_DISABLED)

    try:
        raw_user, raw_global = client.mget([user_key(user_id, current), global_key(current)])
        used = int(raw_user or 0)
        global_used = int(raw_global or 0)
    except Exception as exc:  # noqa: BLE001
        if _fail_open():
            logger.warning("Redis check failed (%s); fail mode open, allowing turn.", exc)
            return BudgetStatus(True, 0, limit, limit, reset, REASON_FAIL_OPEN)
        logger.error("Redis check failed (%s); fail mode closed, blocking turn.", exc)
        return BudgetStatus(False, 0, limit, 0, reset, REASON_UNAVAILABLE)

    remaining = max(0, limit - used)
    if global_used >= global_daily_limit():
        return BudgetStatus(False, used, limit, 0, reset, REASON_GLOBAL_LIMIT)
    if used >= limit:
        return BudgetStatus(False, used, limit, 0, reset, REASON_USER_LIMIT)
    return BudgetStatus(True, used, limit, remaining, reset, REASON_OK)


def record_usage(
    user_id: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    now: datetime | None = None,
) -> int | None:
    """Add one turn's tokens to the user and global counters in one transaction.

    Returns the user's new total, or None if nothing was written (no tokens,
    limiter off, or Redis error). Never raises.
    """
    total = max(0, int(prompt_tokens or 0)) + max(0, int(completion_tokens or 0))
    if total <= 0:
        return None
    client = _get_client()
    if client is None:
        return None
    current = _now(now)
    ukey = user_key(user_id, current)
    gkey = global_key(current)
    try:
        # MULTI/EXEC: both counters change together or not at all.
        pipe = client.pipeline(transaction=True)
        pipe.incrby(ukey, total)
        pipe.expire(ukey, KEY_TTL_SECONDS)
        pipe.incrby(gkey, total)
        pipe.expire(gkey, KEY_TTL_SECONDS)
        results = pipe.execute()
        return int(results[0])
    except Exception:  # noqa: BLE001
        logger.exception("Redis record_usage failed for %d tokens; usage not counted.", total)
        return None
