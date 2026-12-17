"""Local exclusive lock for serializing CLI operations on the same run."""

from __future__ import annotations

import json
import os
import socket
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator

from .config import Config


@contextmanager
def run_lock(config: Config) -> Iterator[None]:
    """Fail promptly on concurrent/stale locks rather than risking paid retries.

    A crash can leave this marker behind. Its host and PID support manual
    inspection; the program never guesses whether a different process is dead.
    Use a normal local filesystem with reliable exclusive-create semantics.
    """
    config.work_root.mkdir(parents=True, exist_ok=True)
    path = config.work_root / f".{config.run_id}.lock"
    token = uuid.uuid4().hex
    metadata = {
        "token": token, "pid": os.getpid(), "host": socket.gethostname(),
        "created_at": datetime.now(timezone.utc).isoformat(), "run_id": config.run_id,
    }
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise RuntimeError(
            f"Run is locked: {path}. Another command may be active. "
            "After a crash, inspect the lock's host/PID and the run manifest; "
            "remove the lock only after confirming no process is using this run."
        ) from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(metadata, handle)
        yield
    finally:
        # Remove only the marker created by this operation, never a replacement.
        try:
            current = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(current, dict) and current.get("token") == token:
                path.unlink()
        except (OSError, ValueError):
            pass

