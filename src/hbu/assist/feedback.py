"""Decide what to say and when: safety rules + a non-spamming feedback manager.

Priorities: safety > correction > guidance > descriptive. Non-safety messages
respect a global cooldown; identical messages are not repeated within the
de-duplication window; descriptive messages are rate-limited further; quiet
mode keeps only safety alerts. Guidance/corrections that arrive during a
cooldown wait in a small queue instead of being lost.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from hbu.assist.strings import Strings
from hbu.config import AssistCfg
from hbu.perception.vocabulary import ObjectVocabulary
from hbu.schemas import Feedback, FrameContext, Priority

CATEGORY_PRIORITY = {
    "descriptive": Priority.DESCRIPTIVE,
    "guidance": Priority.GUIDANCE,
    "correction": Priority.CORRECTION,
    "safety": Priority.SAFETY,
}


@dataclass
class Candidate:
    text: str
    category: str
    key: str
    highlight: list[int] = field(default_factory=list)
    cooldown_s: float | None = None

    @property
    def priority(self) -> int:
        return int(CATEGORY_PRIORITY[self.category])


class SafetyMonitor:
    def __init__(self, rules: dict[str, Any], vocab: ObjectVocabulary, strings: Strings, fps: float) -> None:
        self.rules = rules.get("rules", [])
        self.fast = float(rules.get("fast_speed_per_s", 0.6))
        self.vocab = vocab
        self.strings = strings
        self.fps = fps

    def check(self, ctx: FrameContext, completed_steps: set[str]) -> list[Candidate]:
        out: list[Candidate] = []
        held = [i for i in ctx.interactions if i.relation in ("holding", "using")]
        held_ids = {i.object_id for i in held}
        for rule in self.rules:
            kind = rule.get("type")
            if kind == "hot_object_fast":
                for it in held:
                    obj = ctx.object_by_id(it.object_id)
                    if obj is None or not self.vocab.is_hot(obj.label, completed_steps):
                        continue
                    hm = ctx.motion.hands.get(it.hand_key or "")
                    speed = max(obj.speed, hm.speed if hm else 0.0) * self.fps
                    if speed >= self.fast:
                        out.append(
                            Candidate(
                                self.strings.get(rule["message"], object=obj.spoken_label),
                                "safety",
                                f"{rule['id']}_{obj.track_id}",
                                [obj.track_id],
                                rule.get("cooldown_s"),
                            )
                        )
            elif kind == "label_held":
                for it in held:
                    obj = ctx.object_by_id(it.object_id)
                    if obj is not None and obj.label in rule.get("labels", []):
                        out.append(
                            Candidate(
                                self.strings.get(rule["message"], object=obj.spoken_label),
                                "safety",
                                f"{rule['id']}_{obj.track_id}",
                                [obj.track_id],
                                rule.get("cooldown_s"),
                            )
                        )
            elif kind == "walking_away":
                for p in ctx.persons:
                    if ctx.motion.persons.get(p.track_id, 0.0) * self.fps < rule.get("person_speed_per_s", 0.5):
                        continue
                    for o in ctx.objects:
                        if o.track_id in held_ids or not self.vocab.is_hot(o.label, completed_steps):
                            continue
                        dist = math.dist(p.bbox.center, o.bbox.center) / ctx.diag
                        if dist >= rule.get("min_distance", 0.35):
                            out.append(
                                Candidate(
                                    self.strings.get(rule["message"], object=o.spoken_label),
                                    "safety",
                                    f"{rule['id']}_{o.track_id}",
                                    [o.track_id],
                                    rule.get("cooldown_s"),
                                )
                            )
        return out


class FeedbackManager:
    def __init__(self, cfg: AssistCfg) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.last_any = -1e9
        self.last_priority = -1
        self.last_descriptive = -1e9
        self.last_by_key: dict[str, float] = {}
        self.last_by_text: dict[str, float] = {}
        self.queue: list[Candidate] = []
        self.emitted: list[Feedback] = []
        # distinct (reason, message) pairs held back; a message re-offered every frame counts once
        self.suppressed: dict[str, int] = {"cooldown": 0, "duplicate": 0, "quiet": 0, "rate_limit": 0}
        self._counted: set[tuple[str, str, str]] = set()

    def _suppress(self, reason: str, c: Candidate) -> None:
        token = (reason, c.key, c.text)
        if token not in self._counted:
            self._counted.add(token)
            self.suppressed[reason] += 1

    def _modalities(self) -> list[str]:
        m, out = self.cfg.modalities, self.cfg.output  # Q8: speech | text | both
        text, audio = m.text and out != "speech", m.audio and out != "text"
        return [name for name, on in (("text", text), ("audio", audio), ("visual", m.visual)) if on]

    def _shape(self, text: str) -> str:
        if self.cfg.verbosity == "brief":
            first = text.split(". ")[0]
            return first if first.endswith((".", "!", "?")) else first + "."
        return text

    def _is_duplicate(self, c: Candidate, now: float) -> bool:
        window = self.cfg.dedup_window_s
        return (now - self.last_by_text.get(c.text, -1e9) < window) or (
            now - self.last_by_key.get(c.key, -1e9) < (c.cooldown_s or window)
        )

    def submit(self, candidates: list[Candidate], ctx: FrameContext) -> list[Feedback]:
        now = ctx.timestamp
        out: list[Feedback] = []
        pending = sorted(self.queue + candidates, key=lambda c: c.priority, reverse=True)
        self.queue = []
        for c in pending:
            if self._is_duplicate(c, now):
                self._suppress("duplicate", c)
                continue
            if self.cfg.quiet_mode and c.category != "safety":
                self._suppress("quiet", c)
                continue
            if c.category == "safety":
                cooldown = c.cooldown_s or self.cfg.safety_cooldown_s
                if now - self.last_by_key.get(c.key, -1e9) < cooldown:
                    self._suppress("cooldown", c)
                    continue
            else:
                gap = now - self.last_any
                # a more important message may interrupt the cooldown of a less important one
                preempts = c.priority > self.last_priority and gap >= self.cfg.min_gap_s
                if out or (gap < self.cfg.cooldown_s and not preempts):
                    self._suppress("cooldown", c)
                    if c.category in ("guidance", "correction"):
                        self.queue.append(c)
                    continue
                if c.category == "descriptive" and now - self.last_descriptive < self.cfg.descriptive_interval_s:
                    self._suppress("rate_limit", c)
                    continue
            fb = Feedback(
                text=self._shape(c.text),
                priority=c.priority,
                category=c.category,
                frame_idx=ctx.frame_idx,
                timestamp=now,
                modalities=self._modalities(),
                key=c.key,
                overlay_instructions={"highlight": c.highlight} if c.highlight else {},
            )
            out.append(fb)
            self.last_any = now
            self.last_priority = c.priority
            self.last_by_key[c.key] = now
            self.last_by_text[c.text] = now
            if c.category == "descriptive":
                self.last_descriptive = now
        # keep only the newest queued message per key, at most a few
        dedup: dict[str, Candidate] = {}
        for c in self.queue:
            dedup[c.key] = c
        self.queue = sorted(dedup.values(), key=lambda c: c.priority, reverse=True)[:3]
        self.emitted += out
        return out
