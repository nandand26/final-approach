"""RAG settings. Constants only: no logic, no file I/O.

Every corpus-specific rule lives here, so the other src/rag modules stay generic.
"""

from __future__ import annotations

from pathlib import Path

# Project root: src/rag/config.py -> src/rag -> src -> aviation_agent/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = PROJECT_ROOT / "data" / "raw"
VECTORSTORE = PROJECT_ROOT / "data" / "vectorstore"
MANIFEST = PROJECT_ROOT / "rag_sources.yaml"

# Required on every manifest entry, whatever the corpus.
GLOBAL_REQUIRED_FIELDS = (
    "file",
    "corpus",
    "title",
    "url",
    "downloaded",
    "text_layer",
    "verified",
    "derived_from",
)

# Fields that hold dates. When present they must be int YYYYMMDD.
DATE_FIELDS = ("downloaded", "effective_from", "effective_to")

ALLOWED_TEXT_LAYERS = ("native", "ocr", "llm_transcription")

# A value that means "not filled in yet". Validation rejects it.
PLACEHOLDER_VALUE = "TODO"

# Chunk sizes are passed to Gemini File Search, which does the chunking itself
# (scripts/ingest_docs.py sends them as max_tokens_per_chunk / max_overlap_tokens).
# Tokens are counted by Gemini's own tokenizer.
CORPORA = {
    "rights": {
        # Max size of ONE chunk, in tokens. Change only this number to change chunk size.
        # 512 is the most Gemini File Search allows (it rejected 600 with
        # "Number of tokens per chunk must be between 0 and 512", 2026-12-03).
        "chunk_size_tokens": 512,
        # Tokens repeated from the end of one chunk at the start of the next.
        "overlap_tokens": 80,
        "required_fields": (
            "jurisdiction",
            "regulator",
            "authority",
            "version",
            "effective_from",
            "effective_to",
        ),
    },
    # Placeholder: not used yet. Sizes stay None until the specs corpus exists.
    "specs": {
        "chunk_size_tokens": None,
        "overlap_tokens": None,
        "required_fields": (),
    },
}
