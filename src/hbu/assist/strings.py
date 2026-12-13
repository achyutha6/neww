"""User-facing strings loaded per language from ``configs/strings/<lang>.yaml``."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from hbu.config import load_yaml


class Strings:
    def __init__(self, strings_dir: Path, language: str = "en") -> None:
        base = load_yaml(strings_dir / "en.yaml") or {}
        localized = {}
        path = strings_dir / f"{language}.yaml"
        if language != "en" and path.is_file():
            localized = load_yaml(path) or {}
        self.table: dict[str, str] = {**base, **localized}

    def get(self, key: str, **kwargs: object) -> str:
        template = self.table.get(key, key)
        return template.format_map(defaultdict(str, {k: v for k, v in kwargs.items()}))


def sentence(text: str) -> str:
    """Capitalise the first letter and end with punctuation (a full stop if there is none)."""
    text = text.strip()
    if not text:
        return text
    text = text[0].upper() + text[1:]
    return text if text[-1] in ".!?" else text + "."
