"""Fuse rule and classifier scores, smooth over time and merge windows into ActivityEvent segments."""

from __future__ import annotations

from dataclasses import dataclass, field

from hbu.activity.rules import RuleResult
from hbu.schemas import ActivityEvent

MODES = ("rules", "classifier", "hybrid")


@dataclass
class _Segment:
    label: str
    start: int
    end: int
    scores: list[float] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    objects: list[str] = field(default_factory=list)
    participants: list[str] = field(default_factory=list)


class TemporalFusion:
    """Hybrid fusion with minimum-duration (hysteresis) smoothing.

    A new label replaces the current one only after it wins ``min_windows``
    consecutive windows, which removes one-window flicker. The new segment is
    back-dated to the first of those windows.
    """

    def __init__(
        self,
        labels: list[str],
        rule_weight: float,
        unknown_threshold: float,
        min_windows: int,
        fallback: str = "unclear",
        mode: str = "hybrid",
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.labels = labels
        self.rule_weight = rule_weight
        self.unknown_threshold = unknown_threshold
        self.min_windows = max(1, min_windows)
        self.fallback = fallback
        self.mode = mode
        self.reset()

    def reset(self) -> None:
        self.current: _Segment | None = None
        self.segments: list[_Segment] = []
        self._cand: str | None = None
        self._cand_count = 0
        self._cand_start = 0
        self._cand_scores: list[float] = []

    def fuse(self, rules: list[RuleResult], clf: dict[str, float] | None) -> list[tuple[str, float]]:
        rule_scores = {r.label: r.score for r in rules}
        use_clf = clf is not None and self.mode != "rules"
        use_rules = self.mode != "classifier" or clf is None
        out: dict[str, float] = {}
        for label in self.labels:
            r = rule_scores.get(label, 0.0)
            c = clf.get(label, 0.0) if clf else 0.0
            if use_rules and use_clf and label not in clf:
                out[label] = r  # an activity the classifier was never trained on: the rules alone decide
            elif use_rules and use_clf:
                out[label] = self.rule_weight * r + (1 - self.rule_weight) * c
            elif use_clf:
                out[label] = c
            else:
                out[label] = r
        return sorted(out.items(), key=lambda kv: kv[1], reverse=True)

    def source(self, clf_available: bool) -> str:
        if not clf_available:
            return "rules"
        return self.mode

    def step(
        self,
        window_start: int,
        window_end: int,
        ranked: list[tuple[str, float]],
        evidence: dict[str, list[str]],
        objects: list[str],
        participants: list[str],
    ) -> bool:
        """Consume one window; returns True when the accepted label changed."""
        top, score = ranked[0] if ranked else (self.fallback, 0.0)
        if score < self.unknown_threshold:
            top = self.fallback
        if self.current is None:
            self.current = _Segment(top, 0, window_end, [score], evidence.get(top, []), objects, participants)
            return True
        if top == self.current.label:
            self.current.end = window_end
            self.current.scores.append(score)
            if evidence.get(top):
                self.current.evidence = evidence[top]
            if objects:
                self.current.objects = sorted(set(self.current.objects) | set(objects))
            self._cand, self._cand_count, self._cand_scores = None, 0, []
            return False
        if top == self._cand:
            self._cand_count += 1
            self._cand_scores.append(score)
        else:
            self._cand, self._cand_count, self._cand_start, self._cand_scores = top, 1, window_start, [score]
        self.current.end = window_end
        if self._cand_count >= self.min_windows:
            self.current.end = self._cand_start - 1
            self.segments.append(self.current)
            self.current = _Segment(
                top, self._cand_start, window_end, list(self._cand_scores), evidence.get(top, []), objects, participants
            )
            self._cand, self._cand_count, self._cand_scores = None, 0, []
            return True
        return False

    def current_event(self, source: str) -> ActivityEvent | None:
        if self.current is None:
            return None
        return _to_event(self.current, source)

    def finish(self, last_frame: int, source: str) -> list[ActivityEvent]:
        segs = list(self.segments)
        if self.current is not None:
            self.current.end = max(self.current.end, last_frame)
            segs.append(self.current)
        return [_to_event(s, source) for s in segs if s.end >= s.start]


def _to_event(s: _Segment, source: str) -> ActivityEvent:
    conf = sum(s.scores[-5:]) / len(s.scores[-5:]) if s.scores else 0.0
    return ActivityEvent(
        activity_label=s.label,
        confidence=conf,
        start_frame=s.start,
        end_frame=s.end,
        participants=list(s.participants),
        evidence=list(s.evidence),
        source=source,
        objects=list(s.objects),
    )


def frame_labels(events: list[ActivityEvent], n_frames: int, fallback: str = "idle") -> list[str]:
    """Expand segments into one label per frame."""
    labels = [fallback] * n_frames
    for e in events:
        for f in range(max(0, e.start_frame), min(n_frames, e.end_frame + 1)):
            labels[f] = e.activity_label
    return labels
