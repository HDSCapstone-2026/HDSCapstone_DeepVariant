from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class EventLogger:
    """Append-only JSONL logger used by server and workflow controllers."""

    def __init__(self, path: str | Path, experiment_id: str, run_id: str):
        self.path = Path(path)
        self.experiment_id = experiment_id
        self.run_id = run_id
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event_type: str, **fields: Any) -> dict[str, Any]:
        event = {
            "timestamp": utc_now(),
            "experiment_id": self.experiment_id,
            "run_id": self.run_id,
            "event_type": event_type,
            **fields,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True, default=str) + "\n")
            handle.flush()
        return event

