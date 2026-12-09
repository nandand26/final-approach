"""Count the LLM tokens one chat turn uses, across OpenAI and Gemini.

How it works:
- app.py calls start_turn_usage() before it runs the graph, and stop_turn_usage()
  after. In between, a TurnUsage object sits in a ContextVar.
- LangChain calls (supervisor, OpenSky planner, candidate extraction, synthesizer)
  are counted by UsageCallbackHandler. It is attached through LangChain's
  register_configure_hook, so every LangChain model call made in this context
  reports to it, without passing callbacks through the graph config.
- LangGraph copies the context into its worker threads, so parallel spokes are
  counted too. A plain ThreadPoolExecutor does not; nodes.py copies the context
  by hand for the OpenSky planner's timeout pool.
- The two RAG spokes call google-genai directly. rag_search.py passes each
  response to record_genai_usage().
- Mem0 add calls OpenAI through its own SDK and returns no usage, so
  record_mem0_add_usage() estimates it from the text it sends.

Provider counts are used when present. Only when they are missing does the
character estimate max(1, len(text) // 4) apply, so no call is counted as 0.

Outside a turn (no TurnUsage set), every record_* function does nothing.
"""

from __future__ import annotations

import contextvars
import json
import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tracers.context import register_configure_hook

logger = logging.getLogger(__name__)


def estimate_tokens(text: str) -> int:
    """Rough token count for text with no provider count: 4 characters per token."""
    return max(1, len(text or "") // 4)


@dataclass
class UsageEntry:
    """One LLM call: who made it and what it cost."""

    source: str
    prompt_tokens: int
    completion_tokens: int
    estimated: bool


@dataclass
class TurnUsage:
    """Running token total for one chat turn. Safe to add to from several threads."""

    entries: list[UsageEntry] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(
        self,
        source: str,
        prompt_tokens: int,
        completion_tokens: int,
        *,
        estimated: bool = False,
    ) -> None:
        entry = UsageEntry(
            source=source,
            prompt_tokens=max(0, int(prompt_tokens)),
            completion_tokens=max(0, int(completion_tokens)),
            estimated=estimated,
        )
        with self._lock:
            self.entries.append(entry)

    @property
    def prompt_tokens(self) -> int:
        with self._lock:
            return sum(e.prompt_tokens for e in self.entries)

    @property
    def completion_tokens(self) -> int:
        with self._lock:
            return sum(e.completion_tokens for e in self.entries)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


# ---------------------------------------------------------------------------
# Reading usage out of provider responses
# ---------------------------------------------------------------------------

def usage_from_llm_result(response: Any) -> tuple[int, int] | None:
    """(prompt, completion) from a LangChain LLMResult, or None if it has no counts.

    Reads AIMessage.usage_metadata first (set by both langchain-openai and
    langchain-google-genai; Gemini's output_tokens already include thinking
    tokens). Falls back to llm_output["token_usage"] (older OpenAI shape).
    """
    prompt = completion = 0
    for generations in getattr(response, "generations", None) or []:
        for generation in generations or []:
            message = getattr(generation, "message", None)
            usage = getattr(message, "usage_metadata", None) or {}
            prompt += int(usage.get("input_tokens") or 0)
            completion += int(usage.get("output_tokens") or 0)
    if prompt + completion > 0:
        return prompt, completion

    llm_output = getattr(response, "llm_output", None) or {}
    token_usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
    if isinstance(token_usage, dict):
        prompt = int(token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0)
        completion = int(
            token_usage.get("completion_tokens") or token_usage.get("output_tokens") or 0
        )
        if prompt + completion > 0:
            return prompt, completion
    return None


def usage_from_genai_response(response: Any) -> tuple[int, int] | None:
    """(prompt, completion) from a google-genai GenerateContentResponse, or None.

    Prompt includes tool_use_prompt_token_count (the File Search text Gemini read).
    Completion includes thoughts_token_count (thinking tokens are billed as output).
    """
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None
    prompt = int(getattr(usage, "prompt_token_count", 0) or 0) + int(
        getattr(usage, "tool_use_prompt_token_count", 0) or 0
    )
    completion = int(getattr(usage, "candidates_token_count", 0) or 0) + int(
        getattr(usage, "thoughts_token_count", 0) or 0
    )
    if prompt + completion > 0:
        return prompt, completion
    return None


def _messages_text(messages: Any) -> str:
    """Flatten chat-model input (list of lists of messages) to one string."""
    parts: list[str] = []
    for batch in messages or []:
        for message in batch or []:
            parts.append(str(getattr(message, "content", message) or ""))
    return "\n".join(parts)


def _generations_text(response: Any) -> str:
    """Output text of an LLMResult, including structured-output tool calls."""
    parts: list[str] = []
    for generations in getattr(response, "generations", None) or []:
        for generation in generations or []:
            parts.append(str(getattr(generation, "text", "") or ""))
            message = getattr(generation, "message", None)
            tool_calls = getattr(message, "tool_calls", None)
            if tool_calls:
                parts.append(json.dumps(tool_calls, default=str))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# LangChain callback
# ---------------------------------------------------------------------------

class UsageCallbackHandler(BaseCallbackHandler):
    """Adds each LangChain model call's tokens to one TurnUsage."""

    def __init__(self, turn: TurnUsage) -> None:
        super().__init__()
        self.turn = turn
        # run_id -> (prompt text, source label), kept from start to end.
        self._runs: dict[UUID, tuple[str, str]] = {}
        self._lock = threading.Lock()

    def _remember(self, run_id: UUID, text: str, kwargs: dict[str, Any]) -> None:
        with self._lock:
            self._runs[run_id] = (text, _source_from_kwargs(kwargs))

    def _pop(self, run_id: UUID) -> tuple[str, str]:
        with self._lock:
            return self._runs.pop(run_id, ("", "langchain"))

    def on_chat_model_start(
        self, serialized: Any, messages: Any, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self._remember(run_id, _messages_text(messages), kwargs)

    def on_llm_start(
        self, serialized: Any, prompts: list[str], *, run_id: UUID, **kwargs: Any
    ) -> None:
        self._remember(run_id, "\n".join(prompts or []), kwargs)

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        prompt_text, source = self._pop(run_id)
        counts = usage_from_llm_result(response)
        if counts is not None:
            self.turn.add(source, counts[0], counts[1])
            return
        logger.warning("No token usage from %s; using character estimate.", source)
        self.turn.add(
            source,
            estimate_tokens(prompt_text),
            estimate_tokens(_generations_text(response)),
            estimated=True,
        )

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        # A failed call is not billed by either provider. Drop its prompt.
        self._pop(run_id)


def _source_from_kwargs(kwargs: dict[str, Any]) -> str:
    """Best label for a call: the LangGraph node name from the run's metadata."""
    metadata = kwargs.get("metadata") or {}
    node = metadata.get("langgraph_node")
    return str(node) if node else "langchain"


# ---------------------------------------------------------------------------
# Turn context
# ---------------------------------------------------------------------------

_turn_var: contextvars.ContextVar[TurnUsage | None] = contextvars.ContextVar(
    "fa_turn_usage", default=None
)
_handler_var: contextvars.ContextVar[UsageCallbackHandler | None] = contextvars.ContextVar(
    "fa_usage_callback", default=None
)
# When _handler_var holds a handler, LangChain adds it to every run it configures
# in this context. inheritable=True passes it on to child runs.
register_configure_hook(_handler_var, inheritable=True)


def start_turn_usage() -> tuple[TurnUsage, tuple[contextvars.Token, contextvars.Token]]:
    """Begin counting a turn. Pass the returned tokens to stop_turn_usage()."""
    turn = TurnUsage()
    tokens = (_turn_var.set(turn), _handler_var.set(UsageCallbackHandler(turn)))
    return turn, tokens


def stop_turn_usage(tokens: tuple[contextvars.Token, contextvars.Token]) -> None:
    """Stop counting. Calls made after this are not added to the turn."""
    turn_token, handler_token = tokens
    _handler_var.reset(handler_token)
    _turn_var.reset(turn_token)


@contextmanager
def track_turn_usage() -> Iterator[TurnUsage]:
    """with track_turn_usage() as turn: ... (same as start/stop)."""
    turn, tokens = start_turn_usage()
    try:
        yield turn
    finally:
        stop_turn_usage(tokens)


def current_turn_usage() -> TurnUsage | None:
    return _turn_var.get()


# ---------------------------------------------------------------------------
# Calls that do not go through LangChain
# ---------------------------------------------------------------------------

def record_genai_usage(source: str, response: Any, *, prompt_text: str) -> None:
    """Count one google-genai generate_content call. Never raises."""
    turn = _turn_var.get()
    if turn is None:
        return
    try:
        counts = usage_from_genai_response(response)
        if counts is not None:
            turn.add(source, counts[0], counts[1])
            return
        logger.warning("No usage_metadata from %s; using character estimate.", source)
        turn.add(
            source,
            estimate_tokens(prompt_text),
            estimate_tokens(str(getattr(response, "text", "") or "")),
            estimated=True,
        )
    except Exception:  # noqa: BLE001
        logger.exception("Could not record token usage for %s.", source)


def record_estimated_usage(source: str, prompt_text: str, completion_text: str = "") -> None:
    """Count a call whose provider gives no usage, by character estimate. Never raises."""
    turn = _turn_var.get()
    if turn is None:
        return
    try:
        turn.add(
            source,
            estimate_tokens(prompt_text),
            estimate_tokens(completion_text),
            estimated=True,
        )
    except Exception:  # noqa: BLE001
        logger.exception("Could not record estimated token usage for %s.", source)


def _mem0_extraction_prompt() -> str:
    """The system prompt Mem0 2.1 sends on every add, or "" if it can't be imported."""
    try:
        from mem0.configs.prompts import ADDITIVE_EXTRACTION_PROMPT

        return str(ADDITIVE_EXTRACTION_PROMPT)
    except Exception:  # noqa: BLE001
        return ""


def record_mem0_add_usage(interaction: list[dict[str, str]]) -> None:
    """Estimate one Mem0 add: its extraction prompt plus the turn text in,
    and up to the turn text out (the facts it writes back are shorter)."""
    turn_text = "\n".join(str(item.get("content") or "") for item in interaction or [])
    record_estimated_usage(
        "mem0_add",
        _mem0_extraction_prompt() + "\n" + turn_text,
        turn_text,
    )
