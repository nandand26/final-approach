"""Search the two RAG document sets (Gemini File Search) for the chat app.

search_rights(query) → passenger-rights regulations
search_specs(query)  → aircraft type-certificate data sheets

Both return a dict: {"source", "found", "answer", "citations"}.
Errors are raised. The graph node (src/graph/rag_nodes.py) turns them into a note.

The query code is a deliberate copy of ask() in scripts/ingest_docs.py, so that
script stays standalone. If you fix the query in one place, check the other.
"""

from __future__ import annotations

import json
import os
from typing import Any

from src.token_usage import record_genai_usage
from src.rag import config

# Written by scripts/ingest_docs.py --upload: {"rights": "fileSearchStores/...", ...}
STORE_FILE = config.VECTORSTORE / "file_search_stores.json"

# data/ is gitignored, so a container has no STORE_FILE. These env vars give the
# store ids instead. When set they win over the file; locally they are unset.
STORE_ID_ENV = {"rights": "RIGHTS_RAG_STORE_ID", "specs": "SPECS_RAG_STORE_ID"}

# Longest wait for one search, in milliseconds (30_000 = 30 seconds).
# A user is waiting in the chat, so it is much shorter than the script's 2 minutes.
REQUEST_TIMEOUT_MS = 30_000

# We tell Gemini to reply with exactly this when the documents don't answer the question.
# A fixed word is easy to check in code. "Sorry, I couldn't find..." is not.
NOT_FOUND_MARKER = "NO_RELEVANT_TEXT"

# The two document sets store their version under different names in rag_sources.yaml:
# rights uses "version" ("Rev. 4, dated 25 Jan 2023"), specs uses "doc_revision" ("Issue 7, ...").
_VERSION_FIELD = {"rights": "version", "specs": "doc_revision"}

# Rules sent to Gemini with every search, for both document sets.
_BASE_INSTRUCTION = (
    "Search the documents, then answer ONLY from the text you retrieved. "
    "Copy numbers, currencies and units exactly. Never round or convert them. "
    "Say which regulation or aircraft model each value applies to. "
    f"If the documents do not answer the question, reply with exactly {NOT_FOUND_MARKER}."
)
# Extra rules for one document set only. Added to the end of _BASE_INSTRUCTION.
_EXTRA_INSTRUCTION = {
    # The rights set holds both the 1999 treaty and the 2024 limits that replaced its amounts.
    "rights": (
        " For Montreal Convention liability limits, use the 2024 revised limits, "
        "never the original 1999 amounts."
    ),
    # Some data sheets give a value only in a chart, or point to another manual.
    "specs": (
        " If a value is only given in a figure or in another document, "
        "say so and name that figure or document."
    ),
}


def _store_name(corpus: str) -> str:
    """The saved File Search store id for one corpus ("rights" or "specs").

    RIGHTS_RAG_STORE_ID / SPECS_RAG_STORE_ID first, then STORE_FILE.
    Example: "rights" -> "fileSearchStores/finalapproachrights-..."
    """
    override = (os.getenv(STORE_ID_ENV.get(corpus, "")) or "").strip()
    if override:
        return override
    # No file yet means no stores: use {} so the clear error below is raised.
    stores = json.loads(STORE_FILE.read_text(encoding="utf-8")) if STORE_FILE.exists() else {}
    if corpus not in stores:
        raise RuntimeError(f"No File Search store saved for '{corpus}'.")
    return stores[corpus]


def _citations(corpus: str, grounding: Any) -> list[dict[str, Any]]:
    """Distinct {title, version, page} for the chunks the answer used.

    Gemini can retrieve chunks it doesn't use. grounding_supports says which ones it
    used. If that is missing, every retrieved chunk is listed.

    Example: [{"title": "Regulation (EC) No 261/2004...", "version": "Original text...", "page": 5}]
    """
    # Chunks = the pieces of document text Gemini retrieved.
    chunks = grounding.grounding_chunks or []
    # Positions of the chunks the answer used, e.g. {0, 2} = the first and third chunk.
    used = {
        index
        for support in (grounding.grounding_supports or [])
        for index in (support.grounding_chunk_indices or [])
    }
    citations: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks):
        ctx = chunk.retrieved_context  # the chunk's text, page number and metadata
        # Skip chunks with no document info, and chunks the answer didn't use.
        if ctx is None or (used and index not in used):
            continue
        # Our manifest fields come back as a list. Make it a dict, so meta.get("title") works.
        meta = {m.key: m.string_value for m in (ctx.custom_metadata or [])}
        citation = {
            "title": meta.get("title") or ctx.title,  # ctx.title is the backup name
            "version": meta.get(_VERSION_FIELD[corpus]),
            "page": ctx.page_number,  # None when Gemini doesn't return a page
        }
        # Two chunks can come from the same page: list that page once.
        if citation not in citations:
            citations.append(citation)
    return citations


def _search(corpus: str, query: str) -> dict[str, Any]:
    """One Gemini call with File Search on, against one corpus's store.

    Gemini does both jobs in this one call: it searches the documents, then writes
    an answer from what it found.
    """
    # Imported inside the function, the same way scripts/ingest_docs.py does it.
    from google import genai
    from google.genai import types

    # 1. Check the setup before calling the API.
    store_name = _store_name(corpus)
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is not set.")
    # Same default as get_spoke_llm() in src/graph/models.py.
    model = (os.getenv("SPOKE_MODEL") or "gemini-2.5-flash").strip()

    # 2. Ask Gemini. The client reads GOOGLE_API_KEY from the environment by itself.
    system_instruction = _BASE_INSTRUCTION + _EXTRA_INSTRUCTION[corpus]
    client = genai.Client(http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))
    response = client.models.generate_content(
        model=model,
        contents=query,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0,  # least random: we want facts, not variety
            tools=[
                types.Tool(
                    file_search=types.FileSearch(
                        file_search_store_names=[store_name],
                        top_k=5,  # retrieve the 5 best-matching chunks
                    )
                )
            ],
        ),
    )
    # Add this call's tokens to the turn's total (src/token_usage.py).
    record_genai_usage(f"{corpus}_rag", response, prompt_text=system_instruction + query)

    # 3. Read the answer, and the "grounding": the record of which text Gemini retrieved.
    answer = (response.text or "").strip()
    grounding = response.candidates[0].grounding_metadata if response.candidates else None
    has_chunks = bool(grounding and grounding.grounding_chunks)

    # 4. Trust the answer only if all three are true: there is an answer, Gemini retrieved
    #    text, and it didn't reply with the marker. No retrieved text means the answer came
    #    from the model's memory.
    found = bool(answer) and has_chunks and NOT_FOUND_MARKER not in answer

    # 5. If nothing relevant was found, send back an empty answer and no citations.
    return {
        "source": f"{corpus}_rag",  # "rights_rag" or "specs_rag"
        "found": found,
        "answer": answer if found else "",
        "citations": _citations(corpus, grounding) if found else [],
    }


def search_rights(query: str) -> dict[str, Any]:
    """Passenger rights: delays, cancellations, refunds, baggage liability, airline fees."""
    return _search("rights", query)


def search_specs(query: str) -> dict[str, Any]:
    """Aircraft certification data: engines, weights, variants, seating limits."""
    return _search("specs", query)
