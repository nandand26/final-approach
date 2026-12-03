"""Read and validate rag_sources.yaml for one corpus."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.rag import config


class ManifestError(ValueError):
    """Raised once, listing every problem found."""


def _read_entries(manifest_path: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(Path(manifest_path).read_text(encoding="utf-8")) or {}
    entries = data.get("sources") or []
    if not isinstance(entries, list):
        raise ManifestError(f"{manifest_path}: 'sources' must be a list")
    return entries


def load_manifest(corpus: str, manifest_path: Path = config.MANIFEST) -> list[dict[str, Any]]:
    """Return the manifest entries whose `corpus` field equals `corpus`."""
    return [e for e in _read_entries(manifest_path) if e.get("corpus") == corpus]


def _files_on_disk(corpus_dir: Path) -> set[str]:
    """Files directly inside data/raw/<corpus>/, as 'corpus/name'. Skips dotfiles and subfolders."""
    if not corpus_dir.is_dir():
        return set()
    return {
        f"{corpus_dir.name}/{p.name}"
        for p in corpus_dir.iterdir()
        if p.is_file() and not p.name.startswith(".")
    } # gives a list of file paths for all the files inside th corpus folder


def _entry_problems(entry: dict[str, Any], required: tuple[str, ...], data_raw: Path) -> list[str]:
    """Check ONE manifest entry. Return a list of problem messages ([] if the entry is fine).

    It never raises: validate() collects these lists from all entries and raises once.
    """
    # Label used in every message, so you can see which entry is wrong.
    # Falls back to a placeholder if the entry has no `file:` at all.
    name = entry.get("file") or "<entry with no file>"
    problems: list[str] = []

    # 1) Required fields: every name in `required` (global + this corpus's list from
    #    config.py) must appear as a key. Only checks the key exists; values are checked below.
    for field in required:
        if field not in entry:
            problems.append(f"{name}: missing field '{field}'")

    # 2) Empty and placeholder values, on EVERY field (not just required ones):
    #    - None: YAML gives None for an empty value like `url:` with nothing after it.
    #    - "TODO": the placeholder from config.PLACEHOLDER_VALUE, i.e. "not filled in yet".
    #      .strip() ignores surrounding spaces; the match is case-sensitive ("todo" passes).
    for field, value in entry.items():
        if value is None:
            problems.append(f"{name}: '{field}' is empty (None)")
        elif isinstance(value, str) and value.strip() == config.PLACEHOLDER_VALUE: # check if any fields value is still TODO
            problems.append(f"{name}: '{field}' is still {config.PLACEHOLDER_VALUE}")

    # 3) text_layer must be one of the allowed values (native | ocr | llm_transcription).
    #    Skipped when missing/None: steps 1 and 2 already reported that.
    layer = entry.get("text_layer")
    if layer is not None and layer not in config.ALLOWED_TEXT_LAYERS:
        problems.append(f"{name}: text_layer '{layer}' not in {config.ALLOWED_TEXT_LAYERS}")

    # 3b) doc_kind must be one of the allowed values (planning | certification).
    #     Same pattern as text_layer. Only specs entries have doc_kind; for rights it is
    #     absent (None), so this check is skipped.
    doc_kind = entry.get("doc_kind")
    if doc_kind is not None and doc_kind not in config.ALLOWED_DOC_KINDS:
        problems.append(f"{name}: doc_kind '{doc_kind}' not in {config.ALLOWED_DOC_KINDS}")

    # 3c) issuer must be one of the allowed values (UK CAA | FAA).
    #     Same pattern as text_layer / doc_kind. Only specs entries have issuer; for rights
    #     it is absent (None), so this check is skipped.
    issuer = entry.get("issuer")
    if issuer is not None and issuer not in config.ALLOWED_ISSUERS:
        problems.append(f"{name}: issuer '{issuer}' not in {config.ALLOWED_ISSUERS}")

    # 4) Dates (downloaded, effective_from, effective_to) must be an int with 8 digits, YYYYMMDD.
    #    This checks the FORMAT only, not that the date is real (20261399 would pass).
    for field in config.DATE_FIELDS:
        value = entry.get(field)
        if value is None:
            continue  # absence is reported above if the field is required
        # bool is a subclass of int in Python (True == 1), so exclude it explicitly;
        # otherwise `downloaded: true` would count as an int.
        if isinstance(value, bool) or not isinstance(value, int) or len(str(value)) != 8:
            problems.append(f"{name}: '{field}' must be int YYYYMMDD, got {value!r}")

    # 5) verified must be a real boolean (YAML true/false), not "yes" or 1.
    verified = entry.get("verified")
    if verified is not None and not isinstance(verified, bool):
        problems.append(f"{name}: 'verified' must be true/false, got {verified!r}")

    # 6) derived_from must be a string:
    #    - "" (empty) = this file is an original, nothing to check.
    #    - anything else = the source file it was made from (e.g. "_pending/x.pdf"),
    #      which must exist under data/raw/.
    derived = entry.get("derived_from")
    if derived is not None:
        if not isinstance(derived, str):
            problems.append(f"{name}: 'derived_from' must be a string, got {derived!r}")
        elif derived and not (data_raw / derived).exists():
            problems.append(f"{name}: derived_from '{derived}' not found under {data_raw}")

    return problems


def validate(
    corpus: str,
    manifest_path: Path = config.MANIFEST,
    data_raw: Path = config.DATA_RAW,
) -> list[dict[str, Any]]:
    """Check the manifest against data/raw/<corpus>/. Return the entries, or raise ManifestError.

    Collects every problem first, then raises once with the full list.
    manifest_path and data_raw are parameters so tests can point at a temp folder.
    """
    # 0) Unknown corpus (e.g. a typo like "right"): stop at once. Nothing else can be
    #    checked without that corpus's settings in config.CORPORA.
    if corpus not in config.CORPORA:
        raise ManifestError(f"unknown corpus '{corpus}'; known: {sorted(config.CORPORA)}")

    data_raw = Path(data_raw)  # accept a plain string too
    # Fields every entry must have: the global list + this corpus's own list (both in config.py).
    required = config.GLOBAL_REQUIRED_FIELDS + tuple(config.CORPORA[corpus]["required_fields"])
    all_entries = _read_entries(manifest_path)  # every entry in the YAML, all corpora
    problems: list[str] = []  # every problem found goes here; nothing is raised until the end

    # 1) Pick this corpus's entries. An entry counts if EITHER signal says so:
    #    its `corpus:` field, or its `file:` path starting with "<corpus>/".
    #    Using both means a half-mistyped entry is still caught (step 2), not silently skipped.
    entries = [
        e
        for e in all_entries
        if e.get("corpus") == corpus or str(e.get("file") or "").startswith(f"{corpus}/")
    ]

    # 2) The two signals must agree. E.g. `corpus: rights` with `file: specs/x.pdf` is a mistake.
    for e in entries:
        file_field = str(e.get("file") or "")
        if e.get("corpus") != corpus or not file_field.startswith(f"{corpus}/"):
            problems.append(
                f"{file_field or '<no file>'}: corpus field '{e.get('corpus')}' "
                f"and file folder disagree (expected '{corpus}' and '{corpus}/...')"
            )

    # 3) Duplicates: the same `file:` listed in two entries (which metadata would win?).
    listed = [str(e.get("file") or "") for e in entries]
    for f in sorted({f for f in listed if listed.count(f) > 1}):
        problems.append(f"{f}: listed more than once")

    # 4) Disk vs manifest, both directions (set difference = "in A but not in B"):
    #    - a file in data/raw/<corpus>/ with no entry would be ingested without metadata;
    #    - an entry with no file would make the loader crash later.
    #    _files_on_disk skips dotfiles and subfolders, so _pending/ never counts.
    on_disk = _files_on_disk(data_raw / corpus)
    for f in sorted(on_disk - set(listed)):
        problems.append(f"{f}: file is on disk but has no manifest entry")
    for f in sorted(set(listed) - on_disk):
        problems.append(f"{f}: manifest entry but no such file in {data_raw / corpus}")

    # 5) Per-entry checks (fields, TODO/None, text_layer, dates, verified, derived_from).
    #    _entry_problems returns a list; .extend() adds all of them to ours.
    for e in entries:
        problems.extend(_entry_problems(e, required, data_raw))

    # 6) Raise ONCE with every problem, one per line, so all fixes can be done in one go.
    if problems:
        raise ManifestError(
            f"{len(problems)} problem(s) in {manifest_path} for corpus '{corpus}':\n"
            + "\n".join(f"  - {p}" for p in problems)
        )
    return entries  # clean: hand the entries to the loader/chunker
