"""Shared data model passed between pipeline stages.

All coordinates are pixels in the processed frame. ``to_dict`` produces
JSON-serialisable dictionaries for logs and the API.
"""

from __future__ import annotations

import dataclasses
import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

# Relation labels ordered by strength (used for tie-breaking and feature names).
RELATIONS: tuple[str, ...] = ("none", "near", "touching", "holding", "pointing_at", "using")


@dataclass
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def intersection(self, other: BBox) -> float:
        w = min(self.x2, other.x2) - max(self.x1, other.x1)
        h = min(self.y2, other.y2) - max(self.y1, other.y1)
        return max(0.0, w) * max(0.0, h)

    def iou(self, other: BBox) -> float:
        inter = self.intersection(other)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def overlap_ratio(self, other: BBox) -> float:
        """Fraction of *this* box covered by ``other``."""
        return self.intersection(other) / self.area if self.area > 0 else 0.0

    def distance_to(self, other: BBox) -> float:
        """Euclidean distance between box centers."""
        (ax, ay), (bx, by) = self.center, other.center
        return math.hypot(ax - bx, ay - by)

    def distance_to_point(self, x: float, y: float) -> float:
        """Shortest distance from a point to the box (0 when inside)."""
        dx = max(self.x1 - x, 0.0, x - self.x2)
        dy = max(self.y1 - y, 0.0, y - self.y2)
        return math.hypot(dx, dy)

    def gap_to(self, other: BBox) -> float:
        """Shortest edge-to-edge distance between two boxes (0 when overlapping)."""
        dx = max(other.x1 - self.x2, 0.0, self.x1 - other.x2)
        dy = max(other.y1 - self.y2, 0.0, self.y1 - other.y2)
        return math.hypot(dx, dy)

    def contains(self, item: BBox | tuple[float, float]) -> bool:
        if isinstance(item, BBox):
            return self.x1 <= item.x1 and self.y1 <= item.y1 and item.x2 <= self.x2 and item.y2 <= self.y2
        x, y = item
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def expand(self, margin: float) -> BBox:
        return BBox(self.x1 - margin, self.y1 - margin, self.x2 + margin, self.y2 + margin)

    def shifted(self, dx: float, dy: float) -> BBox:
        return BBox(self.x1 + dx, self.y1 + dy, self.x2 + dx, self.y2 + dy)

    def to_list(self) -> list[float]:
        return [round(self.x1, 1), round(self.y1, 1), round(self.x2, 1), round(self.y2, 1)]

    @classmethod
    def from_list(cls, values: list[float] | tuple[float, ...]) -> BBox:
        x1, y1, x2, y2 = (float(v) for v in values)
        return cls(x1, y1, x2, y2)

    @classmethod
    def from_points(cls, points: np.ndarray) -> BBox:
        pts = np.asarray(points, dtype=float)
        return cls(float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))


@dataclass
class Detection:
    label: str  # canonical label after vocabulary mapping (e.g. "kettle")
    conf: float
    bbox: BBox
    track_id: int | None = None
    raw_label: str | None = None  # detector label before mapping (e.g. "bottle")


@dataclass
class Track:
    track_id: int
    label: str
    bbox: BBox
    raw_label: str | None = None
    conf: float = 1.0
    history: deque = field(default_factory=lambda: deque(maxlen=60))  # (frame_idx, BBox)
    velocity: tuple[float, float] = (0.0, 0.0)  # pixels / frame
    speed: float = 0.0  # normalized by frame diagonal, per frame
    last_seen: int = 0
    first_seen: int = 0
    ghost: bool = False  # True while kept alive without a detection
    confirmed_label: str | None = None  # name confirmed by the VLM (proxy objects)

    @property
    def display_label(self) -> str:
        return self.confirmed_label or self.label

    @property
    def spoken_label(self) -> str:
        """The name used in sentences and on screen: ``pill_bottle`` -> ``pill bottle``."""
        return self.display_label.replace("_", " ")

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "raw_label": self.raw_label,
            "confirmed_label": self.confirmed_label,
            "bbox": self.bbox.to_list(),
            "conf": round(self.conf, 3),
            "velocity": [round(v, 2) for v in self.velocity],
            "speed": round(self.speed, 5),
            "ghost": self.ghost,
        }


class HandPose(str, Enum):
    OPEN = "open"
    FIST = "fist"
    PINCH = "pinch"
    POINT = "point"
    UNKNOWN = "unknown"


FINGERTIP_IDS = (4, 8, 12, 16, 20)


@dataclass
class HandState:
    hand_id: int
    side: str  # "left" | "right"
    landmarks: np.ndarray  # (21, 3) pixel x, y and relative depth z
    bbox: BBox
    handedness_conf: float = 1.0
    pose_label: str = HandPose.UNKNOWN.value
    person_id: int | None = None

    @property
    def fingertip_points(self) -> list[tuple[float, float]]:
        return [(float(self.landmarks[i, 0]), float(self.landmarks[i, 1])) for i in FINGERTIP_IDS]

    @property
    def palm_center(self) -> tuple[float, float]:
        idx = [0, 5, 9, 13, 17]
        pts = self.landmarks[idx, :2]
        return (float(pts[:, 0].mean()), float(pts[:, 1].mean()))

    @property
    def key(self) -> str:
        """Stable identifier used across frames (person + side)."""
        return f"p{self.person_id if self.person_id is not None else 'x'}_{self.side}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "hand_id": self.hand_id,
            "side": self.side,
            "person_id": self.person_id,
            "pose_label": self.pose_label,
            "bbox": self.bbox.to_list(),
            "handedness_conf": round(self.handedness_conf, 3),
            "palm_center": [round(v, 1) for v in self.palm_center],
        }


@dataclass
class PersonState:
    track_id: int
    bbox: BBox
    pose: np.ndarray | None = None  # (K, 3) keypoints when pose estimation is enabled
    hands: list[HandState] = field(default_factory=list)

    def face_region(self, ratio: float) -> BBox:
        """Head/face box: from COCO face keypoints when pose is available, else the top
        ``ratio`` of the person box."""
        if self.pose is not None and len(self.pose) >= 5:
            face = np.asarray(self.pose[:5])
            visible = face[face[:, 2] > 0.3] if face.shape[1] > 2 else face
            if len(visible) >= 2:
                box = BBox.from_points(visible[:, :2])
                margin = max(box.width, box.height, 0.08 * self.bbox.height)
                return box.expand(margin * 0.6)
        b = self.bbox
        return BBox(b.x1 + 0.2 * b.width, b.y1, b.x2 - 0.2 * b.width, b.y1 + ratio * b.height)

    def to_dict(self) -> dict[str, Any]:
        return {"track_id": self.track_id, "bbox": self.bbox.to_list(), "hands": [h.to_dict() for h in self.hands]}


@dataclass
class Interaction:
    person_id: int | None
    hand_side: str | None
    object_id: int
    object_label: str
    relation: str  # one of RELATIONS
    confidence: float
    since_frame: int
    hand_key: str | None = None

    @property
    def pair_key(self) -> tuple[str, int]:
        return (self.hand_key or f"p{self.person_id}", self.object_id)

    def describe(self) -> str:
        who = f"{self.hand_side} hand" if self.hand_side else "person"
        return f"{who} {self.relation.replace('_', ' ')} {self.object_label}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "person_id": self.person_id,
            "hand_side": self.hand_side,
            "hand_key": self.hand_key,
            "object_id": self.object_id,
            "object_label": self.object_label,
            "relation": self.relation,
            "confidence": round(self.confidence, 3),
            "since_frame": self.since_frame,
        }


@dataclass
class InteractionEvent:
    kind: str  # "started" | "ended" | "changed"
    frame_idx: int
    interaction: Interaction
    previous_relation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "frame_idx": self.frame_idx,
            "previous_relation": self.previous_relation,
            "interaction": self.interaction.to_dict(),
        }


@dataclass
class HandMotion:
    speed: float = 0.0  # mean normalized speed per frame over the window
    max_speed: float = 0.0
    direction: tuple[float, float] = (0.0, 0.0)  # unit vector of net displacement
    vertical: float = 0.0  # net normalized vertical displacement (negative = upward)
    acceleration: float = 0.0
    energy: float = 0.0  # mean squared normalized speed
    stillness_s: float = 0.0  # seconds the hand has been still (up to now)
    path_length: float = 0.0  # normalized path length over the window
    jerk: float = 0.0
    periodicity: float = 0.0  # autocorrelation peak in [0, 1]
    circularity: float = 0.0  # how circular the recent trajectory is, in [0, 1]

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        return {k: (round(v, 4) if isinstance(v, float) else [round(x, 3) for x in v]) for k, v in d.items()}


@dataclass
class MotionSummary:
    hands: dict[str, HandMotion] = field(default_factory=dict)
    objects: dict[int, float] = field(default_factory=dict)  # track_id -> normalized speed
    persons: dict[int, float] = field(default_factory=dict)

    def dominant_hand(self) -> tuple[str, HandMotion] | None:
        if not self.hands:
            return None
        return max(self.hands.items(), key=lambda kv: kv[1].energy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hands": {k: v.to_dict() for k, v in self.hands.items()},
            "objects": {str(k): round(v, 5) for k, v in self.objects.items()},
            "persons": {str(k): round(v, 5) for k, v in self.persons.items()},
        }


@dataclass
class ActivityEvent:
    activity_label: str
    confidence: float
    start_frame: int
    end_frame: int
    participants: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    source: str = "hybrid"  # rules | classifier | hybrid | vlm
    objects: list[str] = field(default_factory=list)
    domain: str = "hand_object"  # hand_object (interaction layer) | body (pose actions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "activity_label": self.activity_label,
            "confidence": round(self.confidence, 3),
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "participants": self.participants,
            "evidence": self.evidence,
            "source": self.source,
            "objects": self.objects,
            "domain": self.domain,
        }


@dataclass
class SemanticResult:
    text: str
    activity: str | None
    objects: list[str]
    confidence: float
    assistance_suggestion: str | None
    prompt: str
    template: str
    backend: str
    latency_ms: float
    frame_idx: int
    agreement: bool | None = None
    raw_response: str = ""
    step_answer: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["latency_ms"] = round(self.latency_ms, 1)
        d["confidence"] = round(self.confidence, 3)
        return d


@dataclass
class SceneDescription:
    text: str
    activity_events: list[ActivityEvent]
    prompt_used: str | None
    source: str  # rule | vlm | hybrid
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "source": self.source,
            "prompt_used": self.prompt_used,
            "latency_ms": round(self.latency_ms, 1),
            "activity_events": [e.to_dict() for e in self.activity_events],
        }


class Priority(int, Enum):
    DESCRIPTIVE = 0
    GUIDANCE = 1
    CORRECTION = 2
    SAFETY = 3


@dataclass
class Feedback:
    text: str
    priority: int = Priority.DESCRIPTIVE
    category: str = "descriptive"  # descriptive | guidance | correction | safety
    frame_idx: int = 0
    timestamp: float = 0.0
    audio_path: str | None = None
    overlay_instructions: dict[str, Any] = field(default_factory=dict)
    modalities: list[str] = field(default_factory=list)
    key: str = ""  # de-duplication key

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "priority": int(self.priority),
            "category": self.category,
            "frame_idx": self.frame_idx,
            "timestamp": round(self.timestamp, 2),
            "audio_path": self.audio_path,
            "overlay_instructions": self.overlay_instructions,
            "modalities": self.modalities,
        }


@dataclass
class TaskStepStatus:
    step_id: str
    title: str
    status: str = "upcoming"  # upcoming | current | done | done_late | missed | skipped_optional
    optional: bool = False
    completed_frame: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class TaskStatus:
    task_id: str
    title: str
    steps: list[TaskStepStatus]
    current_index: int = 0
    finished: bool = False
    issues: list[dict[str, Any]] = field(default_factory=list)  # missed / out_of_order records

    @property
    def current_step(self) -> TaskStepStatus | None:
        if 0 <= self.current_index < len(self.steps):
            return self.steps[self.current_index]
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "title": self.title,
            "current_index": self.current_index,
            "finished": self.finished,
            "issues": list(self.issues),
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass
class FrameContext:
    frame_idx: int
    timestamp: float
    frame_size: tuple[int, int]  # (width, height)
    persons: list[PersonState] = field(default_factory=list)
    objects: list[Track] = field(default_factory=list)
    interactions: list[Interaction] = field(default_factory=list)
    interaction_events: list[InteractionEvent] = field(default_factory=list)
    motion: MotionSummary = field(default_factory=MotionSummary)
    activity: ActivityEvent | None = None  # current (smoothed) activity
    activity_candidates: list[tuple[str, float]] = field(default_factory=list)
    semantic: SemanticResult | None = None  # latest available VLM result
    task: TaskStatus | None = None
    feedback: list[Feedback] = field(default_factory=list)
    caption: str = ""
    perception_source: str = "real"  # real | synthetic | mock
    free_hands: list[HandState] = field(default_factory=list)  # hands not attached to any person
    ground_truth: dict[str, Any] | None = None  # synthetic runs only (for evaluation)

    @property
    def diag(self) -> float:
        w, h = self.frame_size
        return math.hypot(w, h)

    @property
    def hands(self) -> list[HandState]:
        """All hands: those attached to persons plus unassigned ones (e.g. close-up video)."""
        return [h for p in self.persons for h in p.hands] + list(self.free_hands)

    def object_by_id(self, track_id: int) -> Track | None:
        return next((o for o in self.objects if o.track_id == track_id), None)

    def to_dict(self, compact: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "frame_idx": self.frame_idx,
            "timestamp": round(self.timestamp, 3),
            "interactions": [i.to_dict() for i in self.interactions],
            "activity": self.activity.to_dict() if self.activity else None,
            "caption": self.caption,
        }
        if compact:
            return d
        d.update(
            {
                "persons": [p.to_dict() for p in self.persons],
                "objects": [o.to_dict() for o in self.objects],
                "interaction_events": [e.to_dict() for e in self.interaction_events],
                "motion": self.motion.to_dict(),
                "activity_candidates": [[a, round(s, 3)] for a, s in self.activity_candidates],
                "semantic": self.semantic.to_dict() if self.semantic else None,
                "task": self.task.to_dict() if self.task else None,
                "feedback": [f.to_dict() for f in self.feedback],
                "perception_source": self.perception_source,
            }
        )
        return d
