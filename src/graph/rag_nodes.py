"""Graph nodes for the two RAG spokes: rights_rag and specs_rag.

Same contract as the other spokes: read this call's task, run one search, and
append one {spoke, content} note to turn_notes. A failed search becomes an error
note, so the turn still finishes.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

from src.graph.nodes import _spoke_note, _task_for_spoke
from src.graph.state import AgentState
from src.tools.rag_search import search_rights, search_specs

logger = logging.getLogger(__name__)


def _run_search(
    state: AgentState, spoke: str, search: Callable[[str], dict[str, Any]]
) -> dict:
    """Run one search and pack the result as a note."""
    query = _task_for_spoke(state, spoke)
    try:
        result = search(query)
    except Exception as exc:  # noqa: BLE001
        logger.exception("%s search failed; returning error note.", spoke)
        # "error" in source is what turns the metro station orange.
        result = {
            "source": f"{spoke}_error",
            "found": False,
            "error": f"Document search failed ({type(exc).__name__}).",
        }
    content = f"[{spoke}] Query: {query}\n{json.dumps(result, ensure_ascii=False)}"
    return {"turn_notes": [_spoke_note(spoke, content)]}


def rights_rag_node(state: AgentState) -> dict:
    """Passenger-rights regulations."""
    return _run_search(state, "rights_rag", search_rights)


def specs_rag_node(state: AgentState) -> dict:
    """Aircraft type-certificate data sheets."""
    return _run_search(state, "specs_rag", search_specs)
