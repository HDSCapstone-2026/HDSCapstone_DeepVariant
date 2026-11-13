from __future__ import annotations
import time
from pathlib import Path
import pandas as pd

CLIENT_FIELDS = ["timestamp", "round", "site_id", "num_train_samples", "num_validation_samples",
                 "train_loss", "validation_loss", "accuracy", "precision", "recall", "f1", "training_time_seconds"]


def append_csv(path: str | Path, row: dict, fields: list[str]) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([{field: row.get(field) for field in fields}])
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
