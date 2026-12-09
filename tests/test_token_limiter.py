"""Offline tests for the Redis token limiter and per-turn token counting.

Redis is fakeredis (in memory). No network, no API keys.
"""

from __future__ import annotations

import contextvars
import operator
import threading
from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict

import fakeredis
import pytest
import redis
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult, LLMResult

from src.db import token_limiter as tl
from src import token_usage as tu

NOW = datetime(2026, 12, 10, 15, 30, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (
        "REDIS_URL",
        "USER_DAILY_TOKEN_LIMIT",
        "GLOBAL_DAILY_TOKEN_LIMIT",
        "RATE_LIMIT_FAIL_MODE",
        "RATE_LIMIT_REQUIRE_REDIS",
    ):
        monkeypatch.delenv(name, raising=False)
    tl.reset_client_cache()
    yield
    tl.reset_client_cache()


@pytest.fixture
def fake_redis(monkeypatch):
    server = fakeredis.FakeServer()
    client = fakeredis.FakeRedis(server=server, decode_responses=True)
    monkeypatch.setenv("REDIS_URL", "rediss://default:pw@example.upstash.io:6379")
    monkeypatch.setattr(tl, "_make_client", lambda url: client)
    return client


class _BrokenRedis:
    """Every call fails like a dropped connection."""

    def mget(self, *args, **kwargs):
        raise redis.ConnectionError("down")

    def pipeline(self, *args, **kwargs):
        raise redis.ConnectionError("down")


@pytest.fixture
def broken_redis(monkeypatch):
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6390")
    monkeypatch.setattr(tl, "_make_client", lambda url: _BrokenRedis())


# ---------------------------------------------------------------------------
# Limiter
# ---------------------------------------------------------------------------

def test_status_unpacks_as_six_tuple(fake_redis):
    allowed, used, limit, remaining, reset_utc, reason = tl.check_budget("u1", now=NOW)
    assert (allowed, used, limit, remaining, reason) == (True, 0, 50_000, 50_000, "ok")
    assert reset_utc == datetime(2026, 12, 11, 0, 0, tzinfo=timezone.utc)


def test_keys_ttl_and_utc_day(fake_redis):
    tl.record_usage("u1", 100, 50, now=NOW)
    assert fake_redis.get("fa:tokens:user:u1:2026-12-10") == "150"
    assert fake_redis.get("fa:tokens:global:2026-12-10") == "150"
    for key in ("fa:tokens:user:u1:2026-12-10", "fa:tokens:global:2026-12-10"):
        ttl = fake_redis.ttl(key)
        assert 48 * 3600 - 5 <= ttl <= 48 * 3600


def test_non_utc_time_maps_to_utc_day(fake_redis):
    from datetime import timedelta

    ist = timezone(timedelta(hours=5, minutes=30))
    # 02:00 IST on the 11th is 20:30 UTC on the 10th.
    tl.record_usage("u1", 10, 0, now=datetime(2026, 12, 11, 2, 0, tzinfo=ist))
    assert fake_redis.get("fa:tokens:user:u1:2026-12-10") == "10"


def test_per_user_accumulates_and_blocks_at_limit(fake_redis, monkeypatch):
    monkeypatch.setenv("USER_DAILY_TOKEN_LIMIT", "1000")
    assert tl.record_usage("u1", 300, 200, now=NOW) == 500
    status = tl.check_budget("u1", now=NOW)
    assert status.allowed and status.used == 500 and status.remaining == 500
    assert tl.record_usage("u1", 400, 100, now=NOW) == 1000
    status = tl.check_budget("u1", now=NOW)
    assert not status.allowed
    assert status.reason == tl.REASON_USER_LIMIT
    assert status.used == 1000 and status.remaining == 0


def test_two_users_are_isolated(fake_redis, monkeypatch):
    monkeypatch.setenv("USER_DAILY_TOKEN_LIMIT", "1000")
    tl.record_usage("alice", 1000, 0, now=NOW)
    assert not tl.check_budget("alice", now=NOW).allowed
    bob = tl.check_budget("bob", now=NOW)
    assert bob.allowed and bob.used == 0


def test_new_utc_day_starts_fresh(fake_redis, monkeypatch):
    monkeypatch.setenv("USER_DAILY_TOKEN_LIMIT", "1000")
    tl.record_usage("u1", 1000, 0, now=NOW)
    tomorrow = datetime(2026, 12, 11, 0, 0, 1, tzinfo=timezone.utc)
    assert tl.check_budget("u1", now=tomorrow).allowed


def test_global_circuit_breaker_blocks_everyone(fake_redis, monkeypatch):
    monkeypatch.setenv("USER_DAILY_TOKEN_LIMIT", "1000")
    monkeypatch.setenv("GLOBAL_DAILY_TOKEN_LIMIT", "1500")
    tl.record_usage("alice", 800, 0, now=NOW)
    tl.record_usage("bob", 700, 0, now=NOW)
    carol = tl.check_budget("carol", now=NOW)
    assert not carol.allowed
    assert carol.reason == tl.REASON_GLOBAL_LIMIT
    assert carol.used == 0  # carol's own count is still shown


def test_global_zero_is_kill_switch(fake_redis, monkeypatch):
    monkeypatch.setenv("GLOBAL_DAILY_TOKEN_LIMIT", "0")
    assert tl.check_budget("u1", now=NOW).reason == tl.REASON_GLOBAL_LIMIT


def test_bad_limit_values_fall_back_to_defaults(fake_redis, monkeypatch):
    monkeypatch.setenv("USER_DAILY_TOKEN_LIMIT", "lots")
    monkeypatch.setenv("GLOBAL_DAILY_TOKEN_LIMIT", "-5")
    assert tl.user_daily_limit() == tl.DEFAULT_USER_DAILY_TOKEN_LIMIT
    assert tl.global_daily_limit() == tl.DEFAULT_GLOBAL_DAILY_TOKEN_LIMIT


def test_zero_tokens_writes_nothing(fake_redis):
    assert tl.record_usage("u1", 0, 0, now=NOW) is None
    assert fake_redis.keys("*") == []


def test_concurrent_records_are_atomic(fake_redis):
    threads = [
        threading.Thread(target=tl.record_usage, args=("u1", 10, 5), kwargs={"now": NOW})
        for _ in range(20)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert fake_redis.get("fa:tokens:user:u1:2026-12-10") == "300"
    assert fake_redis.get("fa:tokens:global:2026-12-10") == "300"


def test_fail_closed_when_redis_errors(broken_redis):
    status = tl.check_budget("u1", now=NOW)
    assert not status.allowed
    assert status.reason == tl.REASON_UNAVAILABLE
    # record_usage never raises into the app.
    assert tl.record_usage("u1", 10, 10, now=NOW) is None


def test_fail_open_when_configured(broken_redis, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_FAIL_MODE", "open")
    status = tl.check_budget("u1", now=NOW)
    assert status.allowed and status.reason == tl.REASON_FAIL_OPEN


def test_local_dev_bypass_without_redis_url(monkeypatch, caplog):
    def _no_client(url):
        raise AssertionError("must not build a client without REDIS_URL")

    monkeypatch.setattr(tl, "_make_client", _no_client)
    with caplog.at_level("WARNING"):
        status = tl.check_budget("u1", now=NOW)
    assert status.allowed and status.reason == tl.REASON_DISABLED
    assert "rate limiting is OFF" in caplog.text
    assert tl.record_usage("u1", 10, 10, now=NOW) is None


def test_redis_required_blocks_without_url(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_REQUIRE_REDIS", "true")
    status = tl.check_budget("u1", now=NOW)
    assert not status.allowed and status.reason == tl.REASON_UNCONFIGURED


def test_real_client_factory_accepts_rediss_url():
    """rediss:// builds a TLS connection pool without connecting."""
    client = tl._make_client("rediss://default:pw@example.upstash.io:6379")
    assert client.connection_pool.connection_class.__name__ == "SSLConnection"


# ---------------------------------------------------------------------------
# Token extraction
# ---------------------------------------------------------------------------

def _chat_result(usage: dict | None, text: str = "ok") -> LLMResult:
    message = AIMessage(content=text, usage_metadata=usage) if usage else AIMessage(content=text)
    return LLMResult(generations=[[ChatGeneration(message=message)]])


def test_openai_usage_from_usage_metadata():
    result = _chat_result({"input_tokens": 120, "output_tokens": 30, "total_tokens": 150})
    assert tu.usage_from_llm_result(result) == (120, 30)


def test_openai_usage_from_llm_output_token_usage():
    result = LLMResult(
        generations=[[ChatGeneration(message=AIMessage(content="x"))]],
        llm_output={"token_usage": {"prompt_tokens": 70, "completion_tokens": 9}},
    )
    assert tu.usage_from_llm_result(result) == (70, 9)


def test_gemini_langchain_usage_includes_reasoning():
    # langchain-google-genai puts thinking tokens inside output_tokens.
    usage = {
        "input_tokens": 400,
        "output_tokens": 250,
        "total_tokens": 650,
        "output_token_details": {"reasoning": 200},
    }
    assert tu.usage_from_llm_result(_chat_result(usage)) == (400, 250)


def test_gemini_genai_response_usage():
    from google.genai import types

    response = types.GenerateContentResponse(
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=50,
            tool_use_prompt_token_count=900,
            candidates_token_count=80,
            thoughts_token_count=120,
        )
    )
    assert tu.usage_from_genai_response(response) == (950, 200)


def test_missing_usage_returns_none():
    from google.genai import types

    assert tu.usage_from_llm_result(_chat_result(None)) is None
    assert tu.usage_from_genai_response(types.GenerateContentResponse()) is None


def test_estimate_tokens():
    assert tu.estimate_tokens("") == 1
    assert tu.estimate_tokens("abc") == 1
    assert tu.estimate_tokens("a" * 400) == 100


# ---------------------------------------------------------------------------
# Turn counting through LangChain, threads and LangGraph
# ---------------------------------------------------------------------------

class _UsageModel(BaseChatModel):
    """Chat model that reports fixed usage, like ChatOpenAI / ChatGoogleGenerativeAI."""

    prompt: int = 11
    completion: int = 7

    @property
    def _llm_type(self) -> str:
        return "usage-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        usage = {
            "input_tokens": self.prompt,
            "output_tokens": self.completion,
            "total_tokens": self.prompt + self.completion,
        }
        message = AIMessage(content="answer", usage_metadata=usage)
        return ChatResult(generations=[ChatGeneration(message=message)])


def test_hook_counts_calls_without_passing_callbacks():
    with tu.track_turn_usage() as turn:
        _UsageModel().invoke([HumanMessage(content="hi")])
        _UsageModel(prompt=100, completion=1).invoke("again")
    assert (turn.prompt_tokens, turn.completion_tokens) == (111, 8)
    assert not any(entry.estimated for entry in turn.entries)


def test_fallback_estimate_when_provider_gives_no_usage():
    prompt = "x" * 400
    with tu.track_turn_usage() as turn:
        FakeListChatModel(responses=["y" * 80]).invoke(prompt)
    assert len(turn.entries) == 1
    entry = turn.entries[0]
    assert entry.estimated
    assert entry.prompt_tokens == 100 and entry.completion_tokens == 20


def test_nothing_counted_outside_a_turn():
    with tu.track_turn_usage() as turn:
        pass
    _UsageModel().invoke("after")
    tu.record_estimated_usage("x", "text")
    assert turn.total_tokens == 0
    assert tu.current_turn_usage() is None


def test_pool_thread_counts_only_with_copied_context():
    from concurrent.futures import ThreadPoolExecutor

    with tu.track_turn_usage() as turn:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(_UsageModel().invoke, "plain pool").result()
            pool.submit(contextvars.copy_context().run, _UsageModel().invoke, "copied").result()
    # Plain submit loses the context; copy_context().run (as nodes.py does) keeps it.
    assert turn.total_tokens == 18


def test_langgraph_parallel_nodes_are_counted():
    from langgraph.graph import END, StateGraph
    from langgraph.types import Send

    class S(TypedDict, total=False):
        out: Annotated[list, operator.add]
        task: str

    def fan(state):
        return [Send("worker", {"task": t}) for t in ("a", "b", "c")]

    def worker(state):
        _UsageModel(prompt=10, completion=5).invoke(state["task"])
        return {"out": [state["task"]]}

    def synth(state):
        _UsageModel(prompt=1, completion=1).invoke("sum")
        return {"out": ["done"]}

    graph = StateGraph(S)
    graph.add_node("start", lambda s: {})
    graph.add_node("worker", worker)
    graph.add_node("synth", synth)
    graph.set_entry_point("start")
    graph.add_conditional_edges("start", fan, ["worker"])
    graph.add_edge("worker", "synth")
    graph.add_edge("synth", END)
    app = graph.compile()

    with tu.track_turn_usage() as turn:
        list(app.stream({"out": []}, stream_mode="updates"))
    assert (turn.prompt_tokens, turn.completion_tokens) == (31, 16)
    assert {e.source for e in turn.entries} == {"worker", "synth"}


def test_mem0_add_estimate_includes_extraction_prompt():
    from mem0.configs.prompts import ADDITIVE_EXTRACTION_PROMPT

    interaction = [
        {"role": "user", "content": "Always report altitude in meters."},
        {"role": "assistant", "content": "Noted."},
    ]
    with tu.track_turn_usage() as turn:
        tu.record_mem0_add_usage(interaction)
    entry = turn.entries[0]
    assert entry.source == "mem0_add" and entry.estimated
    assert entry.prompt_tokens >= len(ADDITIVE_EXTRACTION_PROMPT) // 4


def test_rag_search_records_gemini_usage(monkeypatch):
    """rag_search._search passes the genai response to the counter."""
    from google import genai
    from google.genai import types

    from src.tools import rag_search

    class _Models:
        def generate_content(self, **kwargs: Any):
            return types.GenerateContentResponse(
                usage_metadata=types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=60,
                    tool_use_prompt_token_count=500,
                    candidates_token_count=40,
                )
            )

    class _Client:
        def __init__(self, *args, **kwargs):
            self.models = _Models()

    monkeypatch.setattr(genai, "Client", _Client)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("RIGHTS_RAG_STORE_ID", "fileSearchStores/test-rights")
    with tu.track_turn_usage() as turn:
        result = rag_search.search_rights("EU261 delay compensation?")
    assert result["found"] is False
    assert [(e.source, e.prompt_tokens, e.completion_tokens) for e in turn.entries] == [
        ("rights_rag", 560, 40)
    ]


def test_turn_total_feeds_record_usage(fake_redis):
    with tu.track_turn_usage() as turn:
        _UsageModel(prompt=1200, completion=300).invoke("q")
        tu.record_estimated_usage("mem0_add", "z" * 40)
    used = tl.record_usage("u1", turn.prompt_tokens, turn.completion_tokens, now=NOW)
    assert used == 1200 + 300 + 10 + 1
