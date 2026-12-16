"""Lifecycle helpers for per-browser-session Chroma stores."""

import os
import re
import shutil
import time
from pathlib import Path
from typing import Optional


_PRUNE_DONE = False
_SESSION_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")
_HEARTBEAT_NAME = ".scholarlens-session-heartbeat"


def touch_session_store(root: str, session_id: str, ttl_days: Optional[int] = None) -> str:
    """Create/touch this session's store and prune inactive stores older than TTL.

    Active sessions refresh a heartbeat on each Streamlit script run. Cleanup is
    one-time per process start, ignores symlinks, and never removes this session.
    """
    global _PRUNE_DONE
    if not _SESSION_ID_PATTERN.fullmatch(session_id):
        raise ValueError("Invalid session store identifier.")
    ttl_days = ttl_days if ttl_days is not None else int(os.getenv("SCHOLARLENS_SESSION_TTL_DAYS", "30"))
    if ttl_days < 1:
        raise ValueError("Session store TTL must be at least one day.")

    root_path = Path(root).resolve()
    root_path.mkdir(parents=True, exist_ok=True)
    session_path = (root_path / session_id).resolve()
    if session_path.parent != root_path:
        raise ValueError("Session store path escaped its configured root.")
    session_path.mkdir(parents=True, exist_ok=True)
    heartbeat = session_path / _HEARTBEAT_NAME
    heartbeat.touch()

    if not _PRUNE_DONE:
        cutoff = time.time() - ttl_days * 86400
        for candidate in root_path.iterdir():
            if candidate.name == session_id or candidate.is_symlink() or not candidate.is_dir():
                continue
            marker = candidate / _HEARTBEAT_NAME
            try:
                last_seen = marker.stat().st_mtime if marker.is_file() else candidate.stat().st_mtime
                if last_seen < cutoff:
                    shutil.rmtree(candidate)
            except OSError:
                # A concurrent session may be updating/removing the directory.
                continue
        _PRUNE_DONE = True
    return str(session_path)
