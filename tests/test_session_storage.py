import os
import time

import pytest

import src.session_storage as session_storage


def test_session_store_is_isolated_and_old_sessions_are_pruned(tmp_path, monkeypatch):
    monkeypatch.setattr(session_storage, "_PRUNE_DONE", False)
    root = tmp_path / "chroma_sessions"
    old = root / ("a" * 32)
    old.mkdir(parents=True)
    old_marker = old / ".scholarlens-session-heartbeat"
    old_marker.write_text("stale", encoding="utf-8")
    stale = time.time() - 3 * 86400
    os.utime(old_marker, (stale, stale))

    active_path = session_storage.touch_session_store(str(root), "b" * 32, ttl_days=1)

    assert os.path.isdir(active_path)
    assert not old.exists()


def test_session_store_rejects_untrusted_identifier(tmp_path):
    with pytest.raises(ValueError, match="identifier"):
        session_storage.touch_session_store(str(tmp_path), "../../outside")
