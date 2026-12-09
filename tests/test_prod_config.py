"""Offline tests for production config: entrypoint secrets, RAG store ids, DATA_DIR.

The entrypoint writes into a temp dir (STREAMLIT_SECRETS_FILE), so the local
.streamlit/secrets.toml is never read or touched.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import tomllib
from pathlib import Path

import pytest

from src import paths

ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / "scripts" / "entrypoint.sh"

AUTH_ENV = {
    "APP_BASE_URL": "https://finalapproach.example.app/",
    "AUTH_COOKIE_SECRET": "cookie-secret-0123456789abcdef",
    "GOOGLE_CLIENT_ID": "1234-abc.apps.googleusercontent.com",
    "GOOGLE_CLIENT_SECRET": "GOCSPX-test",
}


def _run_entrypoint(tmp_path: Path, extra_env: dict[str, str]) -> tuple[subprocess.CompletedProcess, Path]:
    secrets_file = tmp_path / ".streamlit" / "secrets.toml"
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "STREAMLIT_SECRETS_FILE": str(secrets_file),
        **extra_env,
    }
    # "true" replaces the Streamlit launch, so only the secrets step runs.
    proc = subprocess.run(
        ["sh", str(ENTRYPOINT), "true"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return proc, secrets_file


# ---------------------------------------------------------------------------
# scripts/entrypoint.sh
# ---------------------------------------------------------------------------

def test_entrypoint_writes_default_auth_block(tmp_path):
    proc, secrets_file = _run_entrypoint(tmp_path, AUTH_ENV)
    assert proc.returncode == 0, proc.stderr
    data = tomllib.loads(secrets_file.read_text())
    # app.py calls st.login() with no provider -> default [auth] section.
    assert list(data) == ["auth"]
    assert data["auth"] == {
        "redirect_uri": "https://finalapproach.example.app/oauth2callback",
        "cookie_secret": AUTH_ENV["AUTH_COOKIE_SECRET"],
        "client_id": AUTH_ENV["GOOGLE_CLIENT_ID"],
        "client_secret": AUTH_ENV["GOOGLE_CLIENT_SECRET"],
        "server_metadata_url": "https://accounts.google.com/.well-known/openid-configuration",
    }
    assert oct(secrets_file.stat().st_mode & 0o777) == "0o600"
    # Secret values never go to the log.
    assert AUTH_ENV["GOOGLE_CLIENT_SECRET"] not in proc.stdout + proc.stderr
    assert AUTH_ENV["AUTH_COOKIE_SECRET"] not in proc.stdout + proc.stderr


def test_app_uses_default_login_provider():
    """The test above assumes st.login() is called without a provider name."""
    source = (ROOT / "app.py").read_text()
    assert "on_click=st.login," in source
    assert "st.login(" not in source


def test_generated_file_passes_streamlit_auth_validation(tmp_path, monkeypatch):
    """Streamlit's own st.login() check accepts the file (default provider)."""
    from streamlit import auth_util, config
    from streamlit.runtime import secrets as st_secrets

    proc, secrets_file = _run_entrypoint(tmp_path, AUTH_ENV)
    assert proc.returncode == 0, proc.stderr
    fresh = st_secrets.Secrets()
    monkeypatch.setattr(auth_util, "secrets_singleton", fresh)
    old_files = config.get_option("secrets.files")
    config.set_option("secrets.files", [str(secrets_file)])
    try:
        auth_util.validate_auth_credentials("default")
        assert fresh["auth"]["client_id"] == AUTH_ENV["GOOGLE_CLIENT_ID"]
    finally:
        config.set_option("secrets.files", old_files)


def test_entrypoint_escapes_quotes_and_backslashes(tmp_path):
    env = {**AUTH_ENV, "GOOGLE_CLIENT_SECRET": 'a"b\\c', "GOOGLE_SERVER_METADATA_URL": "https://idp.example/.well-known"}
    proc, secrets_file = _run_entrypoint(tmp_path, env)
    assert proc.returncode == 0, proc.stderr
    data = tomllib.loads(secrets_file.read_text())
    assert data["auth"]["client_secret"] == 'a"b\\c'
    assert data["auth"]["server_metadata_url"] == "https://idp.example/.well-known"


def test_entrypoint_fails_on_partial_auth_env(tmp_path):
    env = {k: v for k, v in AUTH_ENV.items() if k != "GOOGLE_CLIENT_SECRET"}
    proc, secrets_file = _run_entrypoint(tmp_path, env)
    assert proc.returncode == 1
    assert "GOOGLE_CLIENT_SECRET" in proc.stderr
    assert not secrets_file.exists()


def test_entrypoint_rejects_base_url_without_scheme(tmp_path):
    proc, secrets_file = _run_entrypoint(tmp_path, {**AUTH_ENV, "APP_BASE_URL": "finalapproach.app"})
    assert proc.returncode == 1
    assert not secrets_file.exists()


def test_entrypoint_keeps_existing_local_file(tmp_path):
    secrets_file = tmp_path / ".streamlit" / "secrets.toml"
    secrets_file.parent.mkdir(parents=True)
    secrets_file.write_text('[auth]\nredirect_uri = "http://localhost:8501/oauth2callback"\n')
    before = secrets_file.read_bytes()
    proc, _ = _run_entrypoint(tmp_path, {})
    assert proc.returncode == 0, proc.stderr
    assert secrets_file.read_bytes() == before
    assert "keeping existing" in proc.stdout


def test_entrypoint_warns_when_nothing_configured(tmp_path):
    proc, secrets_file = _run_entrypoint(tmp_path, {})
    assert proc.returncode == 0
    assert not secrets_file.exists()
    assert "Google login will fail" in proc.stderr
    assert "REDIS_URL is not set" in proc.stderr


def test_entrypoint_is_executable():
    assert os.access(ENTRYPOINT, os.X_OK)


# ---------------------------------------------------------------------------
# RAG store id overrides
# ---------------------------------------------------------------------------

@pytest.fixture
def rag_search(monkeypatch, tmp_path):
    from src.tools import rag_search as module

    monkeypatch.delenv("RIGHTS_RAG_STORE_ID", raising=False)
    monkeypatch.delenv("SPECS_RAG_STORE_ID", raising=False)
    monkeypatch.setattr(module, "STORE_FILE", tmp_path / "file_search_stores.json")
    return module


def test_store_ids_from_env_without_vectorstore(rag_search, monkeypatch):
    assert not rag_search.STORE_FILE.exists()
    monkeypatch.setenv("RIGHTS_RAG_STORE_ID", "fileSearchStores/rights-prod")
    monkeypatch.setenv("SPECS_RAG_STORE_ID", " fileSearchStores/specs-prod ")
    assert rag_search._store_name("rights") == "fileSearchStores/rights-prod"
    assert rag_search._store_name("specs") == "fileSearchStores/specs-prod"


def test_store_ids_from_local_file(rag_search):
    rag_search.STORE_FILE.write_text(
        json.dumps({"rights": "fileSearchStores/rights-local", "specs": "fileSearchStores/specs-local"})
    )
    assert rag_search._store_name("rights") == "fileSearchStores/rights-local"
    assert rag_search._store_name("specs") == "fileSearchStores/specs-local"


def test_env_override_wins_over_file(rag_search, monkeypatch):
    rag_search.STORE_FILE.write_text(json.dumps({"rights": "fileSearchStores/rights-local"}))
    monkeypatch.setenv("RIGHTS_RAG_STORE_ID", "fileSearchStores/rights-prod")
    assert rag_search._store_name("rights") == "fileSearchStores/rights-prod"


def test_missing_store_still_raises(rag_search):
    with pytest.raises(RuntimeError, match="No File Search store saved for 'specs'"):
        rag_search._store_name("specs")


# ---------------------------------------------------------------------------
# DATA_DIR
# ---------------------------------------------------------------------------

def test_paths_default_to_project_folder(monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.delenv("MEM0_VECTOR_PATH", raising=False)
    assert paths.checkpoint_db_path() == ROOT / "checkpoints.db"
    assert paths.auth_db_path() == ROOT / "auth_sessions.db"
    assert paths.mem0_vector_path() == ROOT / "mem0_store"


def test_paths_move_under_data_dir(monkeypatch, tmp_path):
    data = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data))
    monkeypatch.delenv("MEM0_VECTOR_PATH", raising=False)
    assert paths.checkpoint_db_path() == data / "checkpoints.db"
    assert paths.auth_db_path() == data / "auth_sessions.db"
    assert paths.mem0_vector_path() == data / "mem0_store"
    assert data.is_dir()  # created on first use


def test_mem0_vector_path_env_still_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MEM0_VECTOR_PATH", str(tmp_path / "elsewhere"))
    assert paths.mem0_vector_path() == tmp_path / "elsewhere"


def test_auth_db_uses_data_dir_at_import(monkeypatch, tmp_path):
    from src.db import auth_db

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    try:
        reloaded = importlib.reload(auth_db)
        assert reloaded.AUTH_DB_PATH == tmp_path / "auth_sessions.db"
        reloaded.init_auth_db()
        assert (tmp_path / "auth_sessions.db").exists()
    finally:
        monkeypatch.delenv("DATA_DIR")
        importlib.reload(auth_db)
    assert auth_db.AUTH_DB_PATH == ROOT / "auth_sessions.db"


def test_runtime_modules_use_path_helpers():
    """workflow.py and nodes.py are not reloaded (that opens the real DBs); check the wiring."""
    workflow_src = (ROOT / "src" / "graph" / "workflow.py").read_text()
    nodes_src = (ROOT / "src" / "graph" / "nodes.py").read_text()
    assert "CHECKPOINT_DB_PATH = checkpoint_db_path()" in workflow_src
    assert "_MEM0_DEFAULT_PATH = mem0_vector_path()" in nodes_src


# ---------------------------------------------------------------------------
# Container and host config
# ---------------------------------------------------------------------------

def test_railway_toml():
    data = tomllib.loads((ROOT / "railway.toml").read_text())
    assert data["build"]["builder"] == "DOCKERFILE"
    assert data["deploy"]["healthcheckPath"] == "/_stcore/health"


def test_dockerfile_basics():
    text = (ROOT / "Dockerfile").read_text()
    assert "DATA_DIR=/data" in text
    assert "RATE_LIMIT_REQUIRE_REDIS=true" in text
    assert 'ENTRYPOINT ["/app/scripts/entrypoint.sh"]' in text


def test_dockerignore_keeps_secrets_and_data_out():
    lines = set((ROOT / ".dockerignore").read_text().split())
    for pattern in (".env", ".streamlit/secrets.toml", "*.db", "mem0_store/", "data/", "client_secret_*.json"):
        assert pattern in lines
