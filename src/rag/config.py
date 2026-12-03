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

# Kind of specs document: airport/maintenance planning manual, or a type-certificate data sheet.
# Checked only when an entry has `doc_kind` (i.e. specs entries), like text_layer.
ALLOWED_DOC_KINDS = ("planning", "certification")

# Who published a specs document. Only sources cleared for redistribution:
# UK CAA TCDS ("OFFICIAL - Public ... cleared for unrestricted distribution") or
# FAA TCDS (US federal works). Checked only when an entry has `issuer`, like doc_kind.
ALLOWED_ISSUERS = ("UK CAA", "FAA")

# A value that means "not filled in yet". Validation rejects it.
PLACEHOLDER_VALUE = "TODO"

# Chunk sizes are passed to Gemini File Search, which does the chunking itself
# (scripts/ingest_docs.py sends them as max_tokens_per_chunk / max_overlap_tokens).
# Tokens are counted by Gemini's own tokenizer.
#
# upload_fields: manifest fields sent to Gemini as "custom metadata" with each file.
#   They come back with every search result, so answers can cite and filter on them.
#   Fields missing from an entry are skipped (e.g. "notes" exists on only some entries).
#   Left out on purpose:
#     - corpus, downloaded, derived_from: not useful when answering.
#     - url: Gemini caps each metadata value at 256 chars and some URLs are longer
#       (the DGCA M-II mirror link is ~270). The app looks URLs up here by `file`.
# ask_fields: fields the `--ask` test mode prints next to each retrieved chunk.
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
        # Exactly the fields uploaded before this setting existed (unchanged behaviour).
        "upload_fields": (
            "file",
            "title",
            "jurisdiction",
            "regulator",
            "authority",
            "version",
            "effective_from",
            "effective_to",
            "text_layer",
            "verified",
            "notes",
        ),
        "ask_fields": ("jurisdiction",),
    },
    # Aircraft specifications: Type Certificate Data Sheets (TCDS) from UK CAA / FAA.
    # (Airbus/Boeing planning docs and EASA TCDS were dropped: copyright/proprietary notices.)
    "specs": {
        # Same as rights: 512 is Gemini File Search's maximum chunk size.
        "chunk_size_tokens": 512,
        # Same as rights.
        "overlap_tokens": 80,
        "required_fields": (
            "manufacturer",
            "aircraft_type",
            "variants",
            "aircraft_families",
            "doc_revision",
            "doc_kind",
            "issuer",
        ),
        # variants is NOT uploaded: Gemini lists allow max 10 values (A320 family has 50).
        # It stays in rag_sources.yaml for local lookup; the model names are also in each
        # TCDS's text, so searches still find them. aircraft_families (<= 10) is uploaded
        # instead, as a list value, so results can be filtered by family.
        "upload_fields": (
            "file",
            "title",
            "manufacturer",
            "aircraft_type",
            "aircraft_families",
            "doc_revision",
            "doc_kind",
            "issuer",
            "text_layer",
            "verified",
            "notes",
        ),
        "ask_fields": ("aircraft_type", "doc_revision"),
    },
}
