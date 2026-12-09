"""Where the app keeps its local data files.

Locally nothing changes: checkpoints.db, auth_sessions.db and mem0_store/ stay in
the project folder. In a container, set DATA_DIR (for example /data, a mounted
volume) and all three move under it, so one persistent volume holds them.

MEM0_VECTOR_PATH, when set, still wins for the Mem0 folder.
"""

from __future__ import annotations

import os
from pathlib import Path

# src/paths.py -> src -> aviation_agent/
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def data_dir() -> Path:
    """DATA_DIR if set (created if missing), else the project folder."""
    raw = (os.getenv("DATA_DIR") or "").strip()
    if not raw:
        return PROJECT_ROOT
    path = Path(raw).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def checkpoint_db_path() -> Path:
    """LangGraph SqliteSaver file."""
    return data_dir() / "checkpoints.db"


def auth_db_path() -> Path:
    """Users and the threads they own."""
    return data_dir() / "auth_sessions.db"


def mem0_vector_path() -> Path:
    """Mem0 local Qdrant folder: MEM0_VECTOR_PATH, else <data dir>/mem0_store."""
    raw = (os.getenv("MEM0_VECTOR_PATH") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return data_dir() / "mem0_store"
