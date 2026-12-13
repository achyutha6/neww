"""Interpretable rule engine scoring each activity from window features (``configs/activities.yaml``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hbu.config import load_yaml


@dataclass
class RuleResult:
    label: str
    score: float
    evidence: list[str]


def cue_satisfaction(value: float, op: str, threshold: float) -> float:
    """1 when the condition holds; partial credit that falls off quickly otherwise."""
    if op == ">=":
        if value >= threshold:
            return 1.0
        return max(0.0, value / threshold) ** 2 if threshold > 0 else 0.0
    if op == "<=":
        if value <= threshold:
            return 1.0
        span = max(threshold, 0.05)
        return max(0.0, 1.0 - (value - threshold) / span) ** 2
    raise ValueError(f"Unknown operator {op!r}")


class RuleEngine:
    def __init__(
        self, activities: dict[str, dict[str, Any]], window_seconds: float, required_penalty: float = 0.3
    ) -> None:
        self.activities = activities
        self.window_seconds = window_seconds
        self.required_penalty = required_penalty

    @classmethod
    def from_file(cls, path: str, window_seconds: float) -> RuleEngine:
        data = load_yaml(path) or {}
        return cls(data.get("activities", {}), window_seconds)

    @property
    def labels(self) -> list[str]:
        return list(self.activities)

    def _cue_value(self, cue: dict[str, Any], features: dict[str, float]) -> float:
        if "features" in cue:
            vals = [features.get(k, 0.0) for k in cue["features"]]
            return max(vals) if cue.get("agg", "max") == "max" else min(vals)
        return features.get(cue["feature"], 0.0)

    def score(self, features: dict[str, float]) -> list[RuleResult]:
        results: list[RuleResult] = []
        for label, spec in self.activities.items():
            cues = spec.get("cues", [])
            total = sum(c.get("weight", 1.0) for c in cues) or 1.0
            s = 0.0
            evidence: list[str] = []
            penalty = 1.0
            for c in cues:
                v = self._cue_value(c, features)
                sat = cue_satisfaction(v, c.get("op", ">="), float(c["value"]))
                s += c.get("weight", 1.0) * sat
                if c.get("required") and sat < 0.5:
                    penalty *= self.required_penalty
                if sat >= 0.999 and c.get("evidence"):
                    evidence.append(c["evidence"].format(dur=v * self.window_seconds))
            results.append(RuleResult(label, s / total * penalty, evidence))
        results.sort(key=lambda r: r.score, reverse=True)
        return results
