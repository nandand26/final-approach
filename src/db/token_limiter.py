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

# How the whole file fits together:
#
#   app.py, before a turn  -> check_budget(user_id)
#                              reads both counters from Redis, says yes or no.
#   app.py, after a turn   -> record_usage(user_id, prompt, completion)
#                              adds the turn's tokens to both counters.
#
# Redis only stores two plain numbers per day. There is no reset job:
# a new day means a new key name (the date is in the key), so counting
# starts from zero by itself. Old keys expire after 48 hours.

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)

# Defaults, used when the env var is unset or invalid.
DEFAULT_USER_DAILY_TOKEN_LIMIT = 50_000
DEFAULT_GLOBAL_DAILY_TOKEN_LIMIT = 1_000_000
# 48h, not 24h: a key made at 23:59 UTC must still exist for the whole of
# that day. The extra day is a safety margin; the key is no longer read after
# midnight anyway, because the next day uses a new key name.
KEY_TTL_SECONDS = 48 * 3600
# "fa" = FinalApproach. A prefix keeps our keys apart if the Redis is shared.
KEY_PREFIX = "fa:tokens"

# Reasons check_budget can return. app.py reads these to pick the message
# shown to the user (limit reached, service unavailable, ...).
REASON_OK = "ok"
REASON_USER_LIMIT = "user_limit"
REASON_GLOBAL_LIMIT = "global_limit"
REASON_UNAVAILABLE = "limiter_unavailable"  # Redis error, fail mode closed
REASON_FAIL_OPEN = "limiter_unavailable_fail_open"  # Redis error, fail mode open
REASON_UNCONFIGURED = "limiter_unconfigured"  # no REDIS_URL, Redis required
REASON_DISABLED = "disabled"  # no REDIS_URL, local dev


class BudgetStatus(NamedTuple):
    """Result of check_budget. Unpacks as (allowed, used, limit, remaining, reset_utc, reason)."""

    # NamedTuple: works like a tuple (can be unpacked) but fields have names,
    # so app.py can write status.allowed instead of status[0].
    allowed: bool          # True = run the turn, False = block it
    used: int              # this user's tokens so far today
    limit: int             # this user's daily limit
    remaining: int         # limit - used, never below 0
    reset_utc: datetime    # next UTC midnight, shown in the sidebar
    reason: str            # one of the REASON_* values above


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# These read env vars on every call (not once at import). That way a test, or
# a changed env var, takes effect without restarting Python.

def _env_int(name: str, default: int) -> int:
    """Read a whole-number env var. Bad or negative values fall back to default."""
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        # e.g. USER_DAILY_TOKEN_LIMIT=50k. Warn and keep going, don't crash.
        logger.warning("%s=%r is not an integer; using %d.", name, raw, default)
        return default
    if value < 0:
        logger.warning("%s=%d is negative; using %d.", name, value, default)
        return default
    # 0 is allowed on purpose: GLOBAL_DAILY_TOKEN_LIMIT=0 blocks everyone.
    return value


def user_daily_limit() -> int:
    return _env_int("USER_DAILY_TOKEN_LIMIT", DEFAULT_USER_DAILY_TOKEN_LIMIT)


def global_daily_limit() -> int:
    return _env_int("GLOBAL_DAILY_TOKEN_LIMIT", DEFAULT_GLOBAL_DAILY_TOKEN_LIMIT)


def _redis_url() -> str:
    # Empty string means "no Redis configured".
    return (os.getenv("REDIS_URL") or "").strip()


def _fail_open() -> bool:
    # Only the exact word "open" turns fail-open on. Anything else = closed (safe).
    return (os.getenv("RATE_LIMIT_FAIL_MODE") or "closed").strip().lower() == "open"


def _redis_required() -> bool:
    # True in the Docker image. False on your laptop unless you set it.
    return (os.getenv("RATE_LIMIT_REQUIRE_REDIS") or "").strip().lower() in {"1", "true", "yes"}


# ---------------------------------------------------------------------------
# Keys and time
# ---------------------------------------------------------------------------
# Every function here takes an optional `now`. Real code leaves it None (use
# the clock). Tests pass a fixed time, e.g. 23:59 UTC, to check day rollover.

def _now(now: datetime | None) -> datetime:
    """The given time (or the clock), always converted to UTC."""
    return (now or datetime.now(tz=timezone.utc)).astimezone(timezone.utc)


def _day(now: datetime) -> str:
    """UTC date as text, e.g. "2026-12-19". This goes into the key name."""
    return now.strftime("%Y-%m-%d")


def next_reset_utc(now: datetime | None = None) -> datetime:
    """Next UTC midnight, when today's counters stop applying."""
    current = _now(now)
    midnight = current.replace(hour=0, minute=0, second=0, microsecond=0)  # start of today
    return midnight + timedelta(days=1)  # start of tomorrow


def user_key(user_id: str, now: datetime | None = None) -> str:
    # e.g. fa:tokens:user:1234567890:2026-12-19 (user_id is the Google "sub")
    return f"{KEY_PREFIX}:user:{user_id}:{_day(_now(now))}"


def global_key(now: datetime | None = None) -> str:
    # e.g. fa:tokens:global:2026-12-19 (one key shared by all users)
    return f"{KEY_PREFIX}:global:{_day(_now(now))}"


# ---------------------------------------------------------------------------
# Redis client
# ---------------------------------------------------------------------------
# Making a Redis connection is slow, so we make one and reuse it.
# These module-level variables hold it between calls.

_client: Any | None = None        # the cached connection
_client_url: str | None = None    # the URL it was made for
_warned_disabled = False          # log "limiter OFF" only once, not every turn


def _make_client(url: str) -> Any:
    """One client per URL. rediss:// turns on TLS by itself in redis-py."""
    # Imported here, not at the top, so the app still starts if the redis
    # package is missing and REDIS_URL is unset (local dev).
    import redis

    return redis.Redis.from_url(
        url,
        decode_responses=True,     # get back str, not bytes
        socket_connect_timeout=2,  # give up connecting after 2s ...
        socket_timeout=2,          # ... and waiting for a reply after 2s,
                                   # so a dead Redis can't freeze the chat
        health_check_interval=30,  # re-check an idle connection after 30s
    )


def _get_client() -> Any | None:
    """Cached Redis client, or None when REDIS_URL is unset."""
    global _client, _client_url
    url = _redis_url()
    if not url:
        return None
    # Make a new client the first time, or if REDIS_URL changed since.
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

    # --- Case 1: no REDIS_URL at all -------------------------------------
    client = _get_client()
    if client is None:
        if _redis_required():
            # Production (Docker) without Redis: refuse, so the site can't
            # run with no cap because someone forgot an env var.
            logger.error("REDIS_URL is unset and RATE_LIMIT_REQUIRE_REDIS is on; blocking turn.")
            return BudgetStatus(False, 0, limit, 0, reset, REASON_UNCONFIGURED)
        # Local dev: allow everything, warn once.
        if not _warned_disabled:
            logger.warning("REDIS_URL is unset; token rate limiting is OFF (local dev).")
            _warned_disabled = True
        return BudgetStatus(True, 0, limit, limit, reset, REASON_DISABLED)

    # --- Case 2: Redis configured, read both counters ---------------------
    try:
        # MGET reads both keys in one round trip. A key that doesn't exist
        # yet (first turn of the day) comes back as None, which we treat as 0.
        raw_user, raw_global = client.mget([user_key(user_id, current), global_key(current)])
        used = int(raw_user or 0)
        global_used = int(raw_global or 0)
    except Exception as exc:  # noqa: BLE001
        # Redis down, timed out, wrong password, ... The fail mode decides.
        if _fail_open():
            logger.warning("Redis check failed (%s); fail mode open, allowing turn.", exc)
            return BudgetStatus(True, 0, limit, limit, reset, REASON_FAIL_OPEN)
        logger.error("Redis check failed (%s); fail mode closed, blocking turn.", exc)
        return BudgetStatus(False, 0, limit, 0, reset, REASON_UNAVAILABLE)

    # --- Case 3: we have the numbers, decide -----------------------------
    remaining = max(0, limit - used)
    # Global cap first: when the whole site is out, say so, even to a user
    # who still has personal budget left.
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
    # Clean the inputs: None -> 0, negatives -> 0. Input tokens + output tokens.
    total = max(0, int(prompt_tokens or 0)) + max(0, int(completion_tokens or 0))
    if total <= 0:
        return None  # e.g. a turn that called no model; nothing to add
    client = _get_client()
    if client is None:
        return None  # limiter off (no REDIS_URL)
    # Work out the keys once, so both use the same day even at 23:59:59.
    current = _now(now)
    ukey = user_key(user_id, current)
    gkey = global_key(current)
    try:
        # MULTI/EXEC: both counters change together or not at all.
        # A pipeline sends all four commands in one trip; transaction=True
        # wraps them so Redis runs them as one block.
        pipe = client.pipeline(transaction=True)
        pipe.incrby(ukey, total)              # user counter += total (creates it at 0 if new)
        pipe.expire(ukey, KEY_TTL_SECONDS)    # (re)set its 48h expiry
        pipe.incrby(gkey, total)              # global counter += total
        pipe.expire(gkey, KEY_TTL_SECONDS)
        results = pipe.execute()              # [user_total, True, global_total, True]
        return int(results[0])                # user's new total for today
    except Exception:  # noqa: BLE001
        # Never crash the chat over bookkeeping. The answer was already shown;
        # we just lose the count for this one turn and log it.
        logger.exception("Redis record_usage failed for %d tokens; usage not counted.", total)
        return None
