"""One JSON line per /ask request (SPEC 9.4). No IP address is written."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import UTC, datetime

_lock = threading.Lock()


def new_trace_id() -> str:
    return uuid.uuid4().hex[:16]


def write_trace(record: dict) -> None:
    from backend.config import settings

    record = {"timestamp": datetime.now(UTC).isoformat(timespec="seconds"), **record}
    record.pop("client", None)
    path = settings.trace_path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass  # tracing must never break an answer
