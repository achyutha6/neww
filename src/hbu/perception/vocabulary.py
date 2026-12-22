"""Detector-label -> canonical-object mapping loaded from ``configs/object_vocabulary.yaml``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hbu.config import Config, load_yaml


@dataclass
class ObjectVocabulary:
    canonical: dict[str, dict[str, Any]] = field(default_factory=dict)
    passthrough_unknown: bool = True
    non_interactive: set[str] = field(default_factory=set)
    tracked_pairs: list[tuple[str, str]] = field(default_factory=list)
    rule_pairs: list[tuple[str, str]] = field(default_factory=list)  # rule-only pair features (not the classifier)
    groups: dict[str, list[str]] = field(default_factory=dict)  # a name standing for several labels (e.g. food)
    _reverse: dict[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        for name, spec in self.canonical.items():
            for raw in spec.get("detector_labels", []):
                self._reverse[raw.lower()] = name

    @classmethod
    def from_file(cls, path: str | Path) -> ObjectVocabulary:
        data = load_yaml(path) or {}
        return cls(
            canonical=data.get("canonical", {}),
            passthrough_unknown=bool(data.get("passthrough_unknown", True)),
            non_interactive=set(data.get("non_interactive", [])),
            tracked_pairs=[tuple(p) for p in data.get("tracked_pairs", [])],
            rule_pairs=[tuple(p) for p in data.get("rule_pairs", [])],
            groups={k: [str(v).lower() for v in vs] for k, vs in (data.get("groups") or {}).items()},
        )

    def members(self, name: str) -> set[str]:
        """Labels standing for ``name``: the group's labels, or the name itself."""
        return set(self.groups.get(name, [name]))

    def with_overrides(self, overrides: dict[str, str]) -> ObjectVocabulary:
        """A copy where some detector labels map elsewhere (e.g. ``bottle -> pill_bottle``)."""
        unknown = sorted(set(overrides.values()) - set(self.canonical))
        if unknown:
            raise ValueError(f"object_overrides name unknown canonical objects: {unknown}")
        out = ObjectVocabulary(self.canonical, self.passthrough_unknown, set(self.non_interactive), self.tracked_pairs,
                               self.rule_pairs, dict(self.groups))  # fmt: skip
        out._reverse.update({raw.lower(): name for raw, name in overrides.items()})
        return out

    def map(self, raw_label: str) -> str | None:
        """Canonical name for a detector label, or None when it should be dropped."""
        key = raw_label.lower()
        if key in self._reverse:
            return self._reverse[key]
        return key if self.passthrough_unknown else None

    def needs_confirmation(self, canonical: str, raw_label: str | None) -> bool:
        spec = self.canonical.get(canonical, {})
        return bool(spec.get("vlm_confirm")) and (raw_label or canonical) != canonical

    def confirm_name(self, canonical: str, vlm_objects: list[str]) -> str | None:
        """Return the VLM-provided name that confirms a proxy object, if any."""
        names = [n.lower() for n in self.canonical.get(canonical, {}).get("confirm_names", [])]
        for obj in vlm_objects:
            o = obj.lower().strip()
            for n in names:
                if n in o or o in n:
                    return n
        return None

    def is_hot(self, canonical: str, completed_steps: set[str] | None = None) -> bool:
        spec = self.canonical.get(canonical, {})
        if spec.get("hot"):
            return True
        after = spec.get("hot_after_step")
        return bool(after and completed_steps and after in completed_steps)

    def interactive(self, canonical: str) -> bool:
        return canonical not in self.non_interactive

    @property
    def object_names(self) -> list[str]:
        """Canonical interactive object names in a stable order (used for feature vectors)."""
        return [n for n in self.canonical if n not in self.non_interactive]


def load_vocabulary(cfg: Config, task: str | None = None) -> ObjectVocabulary:
    """The configured vocabulary plus the ``object_overrides`` of a task routine.

    ``task`` defaults to ``assist.active_task``; pass ``""`` for no routine. The overrides only
    change which canonical object a detector label maps to, so the feature vector (and the
    trained classifier) is the same for every routine.
    """
    vocab = ObjectVocabulary.from_file(cfg.path(cfg.vocabulary_file))
    task = cfg.assist.active_task if task is None else task
    if task:
        path = cfg.path(cfg.assist.tasks_dir) / f"{task}.yaml"
        if path.is_file():
            vocab = vocab.with_overrides((load_yaml(path) or {}).get("object_overrides") or {})
    return vocab
