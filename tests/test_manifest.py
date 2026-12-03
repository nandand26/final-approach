"""Tests for src/rag/manifest.py (manifest validation). No API calls, no real PDFs.

Run from aviation_agent/ with:  pytest tests/test_manifest.py
Every test builds its own small fake manifest and folder, so it never touches data/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

# Make `src` importable (tests/ has no conftest yet).
# parents[1] = aviation_agent/ (this file is aviation_agent/tests/test_manifest.py).
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# `# noqa: E402` = "imports after code is on purpose" (they need the sys.path line above).
from src.rag.manifest import ManifestError, validate  # noqa: E402


def _write_manifest(path: Path, entries: list[dict]) -> None:
    """Write a small rag_sources.yaml-style file: {"sources": [entries...]}."""
    # sort_keys=False keeps the fields in the order written, like the real manifest.
    path.write_text(yaml.safe_dump({"sources": entries}, sort_keys=False), encoding="utf-8")


def _good_entry(file: str) -> dict:
    """One valid "rights" entry with all 14 required fields (8 global + 6 rights).

    Tests copy it and break ONE thing, so any error must come from that change.
    """
    return {
        "file": file,
        "corpus": "rights",
        "title": "A title",
        "jurisdiction": "IN",
        "regulator": "DGCA",
        "authority": "regulator",
        "version": "Rev 1",
        "effective_from": 20240101,
        "effective_to": 99991231,
        "url": "https://example.org/doc.pdf",
        "downloaded": 20261126,
        "text_layer": "native",
        "verified": True,
        "derived_from": "",
    }


def _fake_data_raw(tmp_path: Path) -> Path:
    """Fake data/raw/rights/ with one file. Its content doesn't matter: validate()
    only checks the file exists; it never opens it."""
    raw = tmp_path / "raw"
    (raw / "rights").mkdir(parents=True)
    (raw / "rights" / "a.pdf").write_bytes(b"%PDF-1.4 stub")
    return raw


def test_validate_passes_on_clean_manifest(tmp_path):
    """Baseline: one good entry + its file on disk -> no error, 1 entry returned.

    Proves the "bad" test below fails because of the planted problems, not because
    the setup itself is wrong. tmp_path is a pytest fixture: a fresh temp folder.
    """
    raw = _fake_data_raw(tmp_path)
    manifest = tmp_path / "sources.yaml"
    _write_manifest(manifest, [_good_entry("rights/a.pdf")])
    # Point validate() at the temp files instead of the real manifest and data/.
    assert len(validate("rights", manifest_path=manifest, data_raw=raw)) == 1


def test_validate_catches_todo_and_missing_file_in_one_error(tmp_path):
    """Two different problems must come back together in ONE ManifestError, not just the first."""
    raw = _fake_data_raw(tmp_path)

    # Problem 1: a field still set to the placeholder "TODO".
    bad = _good_entry("rights/a.pdf")
    bad["url"] = "TODO"
    # Problem 2: an entry whose file does not exist on disk.
    missing = _good_entry("rights/not_there.pdf")
    manifest = tmp_path / "sources.yaml"
    _write_manifest(manifest, [bad, missing])

    # pytest.raises: the test passes only if validate() raises ManifestError.
    # `exc` captures the error so its message can be checked below.
    with pytest.raises(ManifestError) as exc:
        validate("rights", manifest_path=manifest, data_raw=raw)
    message = str(exc.value)
    # Both problems are in the same message.
    assert "rights/a.pdf: 'url' is still TODO" in message
    assert "rights/not_there.pdf: manifest entry but no such file" in message


def test_specs_entry_without_rights_fields_passes(tmp_path):
    """A specs entry has its own fields and none of the rights-only ones
    (jurisdiction, regulator, authority, version, effective_from, effective_to).
    It must still pass: rights-only rules must not apply to specs.
    """
    raw = tmp_path / "raw"
    (raw / "specs").mkdir(parents=True)
    (raw / "specs" / "t.pdf").write_bytes(b"%PDF-1.4 stub")
    specs_entry = {
        # 8 global fields
        "file": "specs/t.pdf",
        "corpus": "specs",
        "title": "A TCDS",
        "url": "https://example.org/t.pdf",
        "downloaded": 20261204,
        "text_layer": "native",
        "verified": True,
        "derived_from": "",
        # specs fields only: no jurisdiction / effective_from / effective_to
        "manufacturer": "Boeing",
        "aircraft_type": "787",
        "variants": ["787-8", "787-9"],
        "aircraft_families": ["787"],
        "doc_revision": "Issue 2",
        "doc_kind": "certification",
        "issuer": "UK CAA",
    }
    manifest = tmp_path / "sources.yaml"
    _write_manifest(manifest, [specs_entry])
    entries = validate("specs", manifest_path=manifest, data_raw=raw)
    assert len(entries) == 1
    assert "jurisdiction" not in entries[0] and "effective_from" not in entries[0]
