"""Logging setup (plain or JSON-structured) and JSON serialisation helpers."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import sys
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "time": self.formatTime(record),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def setup_logging(level: str = "INFO", structured: bool | None = None) -> None:
    """Configure the root logger once. ``HBU_LOG_JSON=1`` switches to JSON lines."""
    if structured is None:
        structured = os.environ.get("HBU_LOG_JSON", "0") == "1"
    root = logging.getLogger()
    root.setLevel(level.upper())
    if getattr(root, "_hbu_configured", False):
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        _JsonFormatter()
        if structured
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    )
    root.handlers[:] = [handler]
    root._hbu_configured = True  # type: ignore[attr-defined]
    for noisy in ("ultralytics", "matplotlib", "PIL", "urllib3", "httpx", "comtypes"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def to_jsonable(obj: Any) -> Any:
    """Convert dataclasses, numpy types, enums and paths into JSON-safe values."""
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return to_jsonable(obj.to_dict())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(to_jsonable(data), fh, indent=2)
