"""Build and test the Gemini File Search store for one RAG corpus.

Gemini File Search is Google's managed RAG: when a file is uploaded, Gemini itself
reads it, chunks it, embeds the chunks and stores them. This script only:
  1. validates rag_sources.yaml (src/rag/manifest.py),
  2. uploads each file with its chunk size and its manifest metadata,
  3. saves the store name so it can be searched later,
  4. can ask a test question against the store.

Usage (from aviation_agent/):
    python scripts/ingest_docs.py --corpus rights --dry-run        # no API calls: show what would be uploaded
    python scripts/ingest_docs.py --corpus rights --upload         # create the store and upload (API, costs a little)
    python scripts/ingest_docs.py --corpus rights --upload --resume  # retry: upload only files not yet in the store
    python scripts/ingest_docs.py --corpus rights --ask "question" # test search against the saved store (API)

Needs GOOGLE_API_KEY in .env for --upload and --ask, and SPOKE_MODEL for --ask.

Flow:
    main() reads the flags, then runs ONE mode:
      --dry-run -> dry_run(): validate -> print what would be sent. No API.
      --upload  -> upload():  validate -> refuse if a store exists (unless --resume)
                              -> create store (or reuse it with --resume) -> save its name
                              -> upload each file not already in the store -> wait for indexing
                              -> print a summary. A network error on one file is recorded
                              as FAILED and the run continues.
      --ask     -> ask():     read saved store name -> ask Gemini with File Search on
                              -> print the answer and the chunks it used.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Make `src` importable when run as a script (same pattern as scripts/evaluate_routing.py).
# parents[1] = aviation_agent/ (this file is aviation_agent/scripts/ingest_docs.py).
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# `# noqa: E402` = "imports after code is on purpose" (they need the sys.path line above).
from src.rag import config  # noqa: E402
from src.rag.manifest import ManifestError, validate  # noqa: E402

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Where the File Search store name is saved, per corpus: {"rights": "fileSearchStores/..."}.
# Needed later to search the store. data/ is gitignored, so this stays local.
STATE_FILE = config.VECTORSTORE / "file_search_stores.json"

# Which manifest fields are uploaded as Gemini "custom metadata" is set PER CORPUS in
# src/rag/config.py (CORPORA[<corpus>]["upload_fields"]), with the reasons for what's left out.

# Limits enforced by Gemini File Search (found by its 400 INVALID_ARGUMENT errors, 2026-12-03).
# Checked here BEFORE any API call, so --dry-run catches them.
GEMINI_MAX_TOKENS_PER_CHUNK = 512
GEMINI_MAX_METADATA_CHARS = 256
GEMINI_MAX_LIST_VALUES = 10  # "StringList cannot have more than 10 values" (2026-12-04)

# File types Gemini should be told explicitly. Python can't guess ".md" (it returns None).
MIME_TYPES = {".pdf": "application/pdf", ".md": "text/markdown", ".txt": "text/plain"}

# Network limits, so a slow Gemini can't hang the script.
REQUEST_TIMEOUT_MS = 120_000      # one API request: 2 minutes
INDEXING_TIMEOUT_S = 600          # waiting for one file to finish indexing: 10 minutes
POLL_EVERY_S = 3                  # how often to check whether indexing is done


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _load_state() -> dict[str, str]:
    """Read the saved store names, e.g. {"rights": "fileSearchStores/abc123"}. {} if none yet."""
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {}


def _save_state(state: dict[str, str]) -> None:
    """Write the store names back to STATE_FILE (creates data/vectorstore/ if missing)."""
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def _custom_metadata(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn one manifest entry into Gemini custom metadata: [{"key": ..., "<type>_value": ...}].

    Which fields are sent comes from the entry's corpus: config.CORPORA[corpus]["upload_fields"].
    Numbers (dates) go in numeric_value so they can be filtered with < and >.
    Booleans become "true"/"false" strings (Gemini has no boolean type).
    Lists (e.g. variants) go in string_list_value as {"values": [...]}, the shape of the
    SDK's types.CustomMetadata / types.StringList (google-genai 2.16.0).
    Missing or empty fields are skipped (e.g. "notes" exists on only some entries).

    Example: {"jurisdiction": "IN", "effective_from": 20230215, "verified": True,
              "variants": ["787-8", "787-9"]} ->
      [{"key": "jurisdiction", "string_value": "IN"},
       {"key": "effective_from", "numeric_value": 20230215.0},
       {"key": "verified", "string_value": "true"},
       {"key": "variants", "string_list_value": {"values": ["787-8", "787-9"]}}]
    """
    items: list[dict[str, Any]] = []
    for key in config.CORPORA[entry["corpus"]]["upload_fields"]:
        value = entry.get(key)
        if value is None or value == "":  # field absent or empty: send nothing for it
            continue
        if isinstance(value, bool):  # check bool before int: bool is a subclass of int
            items.append({"key": key, "string_value": "true" if value else "false"})
        elif isinstance(value, (int, float)):  # dates like 20230215
            items.append({"key": key, "numeric_value": float(value)})
        elif isinstance(value, list):  # e.g. variants: a real list, not the text "['a', 'b']"
            items.append({"key": key, "string_list_value": {"values": [str(v) for v in value]}})
        else:  # everything else (title, jurisdiction, ...) as text
            items.append({"key": key, "string_value": str(value)})
    return items


def _chunking_config(corpus: str) -> dict[str, Any]:
    """Chunk size and overlap from config.py, in the shape Gemini expects.

    Gemini does the actual chunking; we only tell it the sizes (512 / 80 for both corpora).
    """
    settings = config.CORPORA[corpus]
    size, overlap = settings["chunk_size_tokens"], settings["overlap_tokens"]
    if size is None or overlap is None:  # e.g. "specs" has no sizes yet
        raise SystemExit(f"corpus '{corpus}' has no chunk sizes configured yet (see src/rag/config.py)")
    if size > GEMINI_MAX_TOKENS_PER_CHUNK:  # Gemini would reject every upload with a 400
        raise SystemExit(
            f"chunk_size_tokens={size} is over Gemini's limit of {GEMINI_MAX_TOKENS_PER_CHUNK} "
            "(see src/rag/config.py)"
        )
    return {"white_space_config": {"max_tokens_per_chunk": size, "max_overlap_tokens": overlap}}


def _metadata_problems(entries: list[dict[str, Any]]) -> list[str]:
    """Metadata values Gemini would reject: text longer than GEMINI_MAX_METADATA_CHARS,
    or a list with more than GEMINI_MAX_LIST_VALUES items.

    For list values, each item is also checked against the character limit.
    Returns one message per problem ([] if all fine), so all can be fixed in one go.
    """
    problems = []
    for entry in entries:
        for item in _custom_metadata(entry):
            texts = [item["string_value"]] if "string_value" in item else []
            values = item.get("string_list_value", {}).get("values", [])
            if len(values) > GEMINI_MAX_LIST_VALUES:  # Gemini rejects lists longer than 10
                problems.append(
                    f"{entry['file']}: '{item['key']}' is a list of {len(values)} values "
                    f"(Gemini max {GEMINI_MAX_LIST_VALUES})"
                )
            texts += values
            for text in texts:
                if len(text) > GEMINI_MAX_METADATA_CHARS:
                    problems.append(
                        f"{entry['file']}: '{item['key']}' has a value of {len(text)} chars "
                        f"(Gemini max {GEMINI_MAX_METADATA_CHARS})"
                    )
    return problems


def _client():
    """Gemini client with a request timeout. Reads GOOGLE_API_KEY from the environment.

    Imported here, not at the top, so --dry-run works without touching the SDK.
    """
    from google import genai
    from google.genai import types

    if not os.getenv("GOOGLE_API_KEY"):
        raise SystemExit("GOOGLE_API_KEY is not set (put it in .env)")
    # The client picks up GOOGLE_API_KEY by itself; timeout is in milliseconds.
    return genai.Client(http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))


def _validated_entries(corpus: str) -> list[dict[str, Any]]:
    """Run manifest validation; stop cleanly with the full problem list if it fails."""
    try:
        return validate(corpus)
    except ManifestError as exc:
        raise SystemExit(f"MANIFEST INVALID\n{exc}")


# ---------------------------------------------------------------------------
# Mode 1: --dry-run (no API)
# ---------------------------------------------------------------------------

def dry_run(corpus: str) -> int:
    """Show exactly what --upload would send. No API calls."""
    entries = _validated_entries(corpus)          # 1. manifest must be valid
    chunking = _chunking_config(corpus)           # 2. chunk sizes from config.py (<= Gemini's max)
    too_long = _metadata_problems(entries)        # 3. no metadata value over Gemini's 256 chars
    if too_long:
        print("Gemini would reject these metadata values:\n" + "\n".join(f"  - {p}" for p in too_long))
        return 1
    existing = _load_state().get(corpus)          # 4. is a store already saved?
    print(f"Manifest OK: {len(entries)} file(s) in corpus '{corpus}'.")
    print(f"Chunking config: {chunking}")
    print(f"Saved store: {existing or 'none yet (--upload would create one)'}")
    print(f"State file: {STATE_FILE}\n")
    # 4. For each file: size, file type, and every metadata key/value it would carry.
    for entry in entries:
        path = config.DATA_RAW / entry["file"]
        print(f"{entry['file']}  ({path.stat().st_size:,} bytes, mime={MIME_TYPES.get(path.suffix.lower())})")
        for item in _custom_metadata(entry):
            if "string_list_value" in item:  # lists show as a real list, e.g. ['787-8', '787-9']
                value = item["string_list_value"]["values"]
            else:
                value = item.get("string_value", item.get("numeric_value"))
            print(f"    {item['key']:15} = {value!r}")
    return 0


# ---------------------------------------------------------------------------
# Mode 2: --upload (API: creates the store, Gemini chunks + embeds)
# ---------------------------------------------------------------------------

def upload(corpus: str, resume: bool = False) -> int:
    """Create a File Search store (or reuse it with resume=True) and upload the files.

    Without resume: refuses if a store already exists (it would duplicate every document).
    With resume: reuses the saved store and skips files already in it, so a retry after a
    failure only uploads what is missing.
    """
    # 1. Validate BEFORE any API call, so a bad manifest costs nothing.
    #    Also checks Gemini's limits (chunk size, metadata length) up front.
    entries = _validated_entries(corpus)
    chunking = _chunking_config(corpus)
    too_long = _metadata_problems(entries)
    if too_long:
        print("Gemini would reject these metadata values:\n" + "\n".join(f"  - {p}" for p in too_long))
        return 1

    # 2. One store per corpus. Uploading again without --resume would duplicate every
    #    document, so stop.
    state = _load_state()
    if corpus in state and not resume:
        print(
            f"A store already exists for '{corpus}': {state[corpus]}\n"
            "Not uploading again (it would duplicate every document).\n"
            "To upload only the missing files, add --resume."
        )
        return 1

    client = _client()
    already_in_store: dict[str, str] = {}  # display_name -> state, for documents already uploaded
    if corpus in state:
        # 3a. --resume: reuse the saved store, and list what it already holds.
        store_name = state[corpus]
        for doc in client.file_search_stores.documents.list(parent=store_name):
            already_in_store[doc.display_name] = str(getattr(doc.state, "value", doc.state))
        print(f"Resuming store {store_name} ({len(already_in_store)} document(s) already in it)")
    else:
        # 3b. Create the empty store on Google's side.
        store = client.file_search_stores.create(config={"display_name": f"finalapproach-{corpus}"})
        store_name = store.name
        # 4. Save the name right away, so a crash halfway through doesn't leave an untracked store.
        state[corpus] = store_name
        _save_state(state)
        print(f"Created store {store_name}")

    # 5. Upload each file. Gemini reads, chunks and embeds it on its side.
    failed = []
    for entry in entries:
        # Skip files already in the store (only possible with --resume). We display-name
        # each document by its manifest `file`, so that is the key we match on.
        if entry["file"] in already_in_store:
            doc_state = already_in_store[entry["file"]]
            print(f"Skipping {entry['file']} (already in store, state={doc_state})")
            if doc_state == "STATE_FAILED":
                print("    ^ this one FAILED earlier: delete it in the store, then run --resume again")
                failed.append(entry["file"])
            continue

        path = config.DATA_RAW / entry["file"]
        print(f"Uploading {entry['file']} ...", end=" ", flush=True)
        # try/except: a network error on one file (e.g. "Server disconnected") must not
        # crash the whole run. It is recorded as FAILED and the loop moves on.
        try:
            operation = client.file_search_stores.upload_to_file_search_store(
                file_search_store_name=store_name,
                file=path,
                config={
                    "display_name": entry["file"],                    # name shown in Google's console
                    "mime_type": MIME_TYPES.get(path.suffix.lower()),  # file type (needed for .md)
                    "custom_metadata": _custom_metadata(entry),       # our manifest fields
                    "chunking_config": chunking,                      # 600 / 80
                },
            )
            # 6. Uploading returns at once; Gemini then chunks + embeds in the background.
            #    Poll the operation until it says done, or give up after INDEXING_TIMEOUT_S.
            waited = 0
            while not operation.done and waited < INDEXING_TIMEOUT_S:
                time.sleep(POLL_EVERY_S)
                waited += POLL_EVERY_S
                operation = client.operations.get(operation)  # fetch the latest status
        except Exception as exc:  # noqa: BLE001 - report any error for this file and continue
            print(f"FAILED: {type(exc).__name__}: {exc}")
            failed.append(entry["file"])
            continue
        # 7. Record the outcome; keep going with the other files either way.
        if not operation.done:
            print(f"TIMED OUT after {INDEXING_TIMEOUT_S}s")
            failed.append(entry["file"])
        elif operation.error:
            print(f"FAILED: {operation.error}")
            failed.append(entry["file"])
        else:
            print(f"indexed ({waited}s)")

    # 8. Ask Google for the store's final counts, as a cross-check.
    store = client.file_search_stores.get(name=store_name)
    print(
        f"\nStore {store.name}: active={store.active_documents_count} "
        f"pending={store.pending_documents_count} failed={store.failed_documents_count}"
    )
    if failed:
        print("Failed files:", ", ".join(failed))
        print("Re-run with --upload --resume to retry only the missing files.")
        return 1  # non-zero exit: something went wrong
    return 0


# ---------------------------------------------------------------------------
# Mode 3: --ask (API: one test question against the store)
# ---------------------------------------------------------------------------

def ask(corpus: str, question: str, metadata_filter: str | None) -> int:
    """Ask one test question against the saved store and print the answer + its sources."""
    from google.genai import types

    # 1. Need a store (from --upload) and a model name (from .env).
    store_name = _load_state().get(corpus)
    if not store_name:
        raise SystemExit(f"No store saved for '{corpus}'. Run --upload first.")
    model = os.getenv("SPOKE_MODEL")
    if not model:
        raise SystemExit("SPOKE_MODEL is not set (put it in .env)")

    # 2. One Gemini call with the File Search tool on: Gemini searches the store,
    #    takes the top 5 chunks (top_k), and writes an answer from them.
    #    metadata_filter (optional) limits the search, e.g. 'jurisdiction = "IN"'.
    client = _client()
    response = client.models.generate_content(
        model=model,
        contents=question,
        config=types.GenerateContentConfig(
            tools=[
                types.Tool(
                    file_search=types.FileSearch(
                        file_search_store_names=[store_name],
                        top_k=5,
                        metadata_filter=metadata_filter,
                    )
                )
            ]
        ),
    )
    print(f"Q: {question}\n\nA: {response.text}\n")

    # 3. The chunks Gemini retrieved and used ("grounding"), with our metadata attached.
    grounding = response.candidates[0].grounding_metadata if response.candidates else None
    chunks = (grounding.grounding_chunks or []) if grounding else []
    print(f"Sources: {len(chunks)} retrieved chunk(s)")
    ask_fields = config.CORPORA[corpus]["ask_fields"]  # e.g. jurisdiction (rights), aircraft_type (specs)
    for i, chunk in enumerate(chunks, start=1):
        ctx = chunk.retrieved_context  # the File Search part of the grounding chunk
        if ctx is None:
            continue
        # Our custom metadata comes back as a list; turn it into a dict for easy lookup.
        # A list value (e.g. variants) comes back in string_list_value.values.
        meta = {
            m.key: (
                m.string_list_value.values
                if m.string_list_value is not None
                else (m.string_value or m.numeric_value)
            )
            for m in (ctx.custom_metadata or [])
        }
        text = (ctx.text or "").replace("\n", " ")
        extras = "  ".join(f"{f}={meta.get(f)}" for f in ask_fields)
        print(f"  [{i}] {meta.get('file', ctx.title)}  page={ctx.page_number}  {extras}")
        print(f"      {text[:200]}{' …' if len(text) > 200 else ''}")  # first 200 chars of the chunk
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    """Read the flags and run exactly one mode."""
    load_dotenv(_PROJECT_ROOT / ".env")  # makes GOOGLE_API_KEY and SPOKE_MODEL available
    parser = argparse.ArgumentParser(description="Build and test the Gemini File Search store for a RAG corpus.")
    parser.add_argument("--corpus", required=True, choices=sorted(config.CORPORA))
    # Exactly one of --dry-run / --upload / --ask must be given.
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="validate and show what would be uploaded (no API)")
    mode.add_argument("--upload", action="store_true", help="create the store and upload all files (API)")
    mode.add_argument("--ask", metavar="QUESTION", help="ask a test question against the saved store (API)")
    parser.add_argument("--filter", help='optional metadata filter for --ask, e.g. \'jurisdiction = "IN"\'')
    parser.add_argument(
        "--resume",
        action="store_true",
        help="with --upload: reuse the saved store and upload only files not already in it",
    )
    args = parser.parse_args()

    if args.resume and not args.upload:
        parser.error("--resume only works together with --upload")
    if args.dry_run:
        return dry_run(args.corpus)
    if args.upload:
        return upload(args.corpus, resume=args.resume)
    return ask(args.corpus, args.ask, args.filter)


if __name__ == "__main__":
    raise SystemExit(main())  # the mode's return value becomes the exit code (0 = OK)
