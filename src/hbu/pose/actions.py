"""Body-action recognition from COCO-17 skeletons: standing, sitting, walking, lying_down,
waving, bending, falling.

Per person and frame a feature vector is built from the time-based pose features
(torso angle, body-centre drop, drop speed, motion, horizontal speed; body heights per
real second) plus thigh orientation and wrist height/oscillation. Rules and a small
scikit-learn RandomForest (trained on SYNTHETIC skeletons by
``scripts/train_body_actions.py``) are fused like the hand-object activities, smoothed
over a short real-time window, and emitted as :class:`ActivityEvent` with
``domain="body"``. Hand-object actions keep coming from the interaction layer.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from hbu.pose.features import FeatureSettings, PoseFeatures, PoseFeatureTracker
from hbu.pose.keypoints import (
    L_ELBOW,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    L_WRIST,
    R_ELBOW,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
    R_WRIST,
    missing_parts,
)
from hbu.schemas import ActivityEvent, PersonState

LEG_ACTIONS = ("standing", "sitting", "walking")  # need the hips and knees in view
BODY_ACTIONS = ["standing", "sitting", "walking", "lying_down", "waving", "bending", "falling", "reaching"]
FEATURES = [
    "torso_deg", "centre_drop", "window_drop", "drop_speed", "motion", "horizontal_speed",
    "thigh_vertical", "wrist_raise", "wrist_swing", "aspect", "arm_reach",
]  # fmt: skip

# scripted SYNTHETIC skeleton labels -> body action (None = transition, not scored)
SKELETON_LABELS = {
    "stand": "standing", "standing": None, "walking": "walking", "sitting": None, "sit": "sitting",
    "lie": "lying_down", "lying down": None, "sitting down": None, "falling": "falling", "bending": "bending",
    "bend": "bending", "wave": "waving", "reach": "reaching", "reaching": None,
    "rising": None, "crawl": None, "stumble": None, "kneeling": None,
    "kneel": None, "absent": None,
}  # fmt: skip


@dataclass
class ActionSettings:
    min_conf: float = 0.3
    swing_window_s: float = 1.0
    smooth_s: float = 0.6  # majority vote over this much real time
    rule_weight: float = 0.5
    min_segment_s: float = 0.4


def _point(k: np.ndarray, i: int, min_conf: float) -> np.ndarray | None:
    return k[i, :2] if k[i, 2] >= min_conf else None


class ActionFeatureExtractor:
    """Per-person history -> one feature vector per frame."""

    def __init__(self, settings: ActionSettings | None = None, feature_settings: FeatureSettings | None = None) -> None:
        self.s = settings or ActionSettings()
        self.pose = PoseFeatureTracker(feature_settings or FeatureSettings(min_conf=self.s.min_conf))
        self.wrists: deque[tuple[float, float]] = deque()  # (t, x of the raised wrist / size)

    def update(self, t: float, kps: np.ndarray | None, bbox) -> tuple[PoseFeatures, dict[str, float]] | None:
        f = self.pose.update(t, kps, bbox)
        if not f.valid or kps is None:
            return None
        k = np.asarray(kps, float)
        mc = self.s.min_conf
        vis = k[k[:, 2] >= mc, :2]
        size = float(max(np.ptp(vis[:, 0]), np.ptp(vis[:, 1]), 1.0)) if len(vis) else 1.0
        # thighs: 1 = vertical (standing), 0 = horizontal (sitting)
        tv = []
        for hip, knee in ((L_HIP, L_KNEE), (R_HIP, R_KNEE)):
            h, n = _point(k, hip, mc), _point(k, knee, mc)
            if h is not None and n is not None and np.linalg.norm(n - h) > 1:
                tv.append(abs(n[1] - h[1]) / np.linalg.norm(n - h))
        # the highest wrist relative to its own shoulder (positive = above), and its sideways swing
        raise_, raised_x = -1.0, None
        for wrist, shoulder in ((L_WRIST, L_SHOULDER), (R_WRIST, R_SHOULDER)):
            w, sh = _point(k, wrist, mc), _point(k, shoulder, mc)
            if w is not None and sh is not None:
                r = (sh[1] - w[1]) / size
                if r > raise_:
                    raise_, raised_x = r, w[0] / size
        if raised_x is not None and raise_ > 0.05:
            self.wrists.append((t, raised_x))
        while self.wrists and t - self.wrists[0][0] > self.s.swing_window_s:
            self.wrists.popleft()
        if raise_ <= 0.05:
            self.wrists.clear()
        swing = float(np.std([x for _, x in self.wrists])) if len(self.wrists) >= 3 else 0.0
        # reaching: a straight arm pointing out or up (not hanging down), wrist far from the shoulder
        reach = 0.0
        for shoulder, elbow, wrist in ((L_SHOULDER, L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW, R_WRIST)):
            sh, el, wr = _point(k, shoulder, mc), _point(k, elbow, mc), _point(k, wrist, mc)
            if sh is None or el is None or wr is None:
                continue
            v = wr - sh
            span = float(np.linalg.norm(el - sh) + np.linalg.norm(wr - el))
            straight = float(np.linalg.norm(v)) / max(span, 1.0)
            if straight >= 0.9 and v[1] < 0.5 * np.linalg.norm(v):  # more than 60 degrees from hanging down
                reach = max(reach, float(np.linalg.norm(v)) / size)
        w = float(np.ptp(vis[:, 0])) if len(vis) else 0.0
        h = float(np.ptp(vis[:, 1])) if len(vis) else 1.0
        feats = {
            "torso_deg": f.torso_deg,
            "centre_drop": f.centre_drop,
            "window_drop": f.window_drop,
            "drop_speed": f.drop_speed,
            "motion": f.motion,
            "horizontal_speed": f.horizontal_speed,
            "thigh_vertical": float(np.mean(tv)) if tv else 1.0,
            "wrist_raise": raise_,
            "wrist_swing": swing,
            "aspect": w / max(h, 1.0),
            "arm_reach": reach,
        }
        return f, feats


def rule_action(x: dict[str, float]) -> tuple[str, float]:
    """Hand-written rules (thresholds in degrees and body heights per second)."""
    if x["window_drop"] >= 0.3 and x["drop_speed"] >= 0.6 and x["torso_deg"] >= 40:
        return "falling", 0.8
    if x["wrist_raise"] > 0.05 and x["wrist_swing"] >= 0.02:
        return "waving", 0.75
    if x["torso_deg"] >= 55 and x["centre_drop"] >= 0.35:
        return "lying_down", 0.85
    if x["torso_deg"] >= 45:
        return "bending", 0.7
    if x.get("arm_reach", 0.0) >= 0.3 and x["wrist_swing"] < 0.02:
        return "reaching", 0.7
    if x["thigh_vertical"] < 0.6:
        return "sitting", 0.75
    if x["horizontal_speed"] >= 0.15:
        return "walking", 0.7
    return "standing", 0.7


def vector(x: dict[str, float]) -> list[float]:
    return [float(x[k]) for k in FEATURES]


class BodyActionClassifier:
    """RandomForest over :data:`FEATURES` (SYNTHETIC training data)."""

    def __init__(self, model: Any = None, meta: dict[str, Any] | None = None) -> None:
        self.model = model
        self.meta = meta or {}

    @classmethod
    def train(cls, X: list[list[float]], y: list[str], seed: int = 0, **meta: Any) -> BodyActionClassifier:
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(n_estimators=60, max_depth=10, random_state=seed, class_weight="balanced")
        model.fit(np.asarray(X), np.asarray(y))
        return cls(model, {"samples": len(y), "classes": sorted(set(y)), "data": "SYNTHETIC skeletons", **meta})

    def proba(self, x: dict[str, float]) -> dict[str, float]:
        p = self.model.predict_proba(np.asarray([vector(x)]))[0]
        return {str(c): float(v) for c, v in zip(self.model.classes_, p, strict=True)}

    def save(self, path: str | Path) -> None:
        import joblib

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "meta": self.meta}, path)

    @classmethod
    def load(cls, path: str | Path) -> BodyActionClassifier | None:
        p = Path(path)
        if not p.is_file():
            return None
        import joblib

        d = joblib.load(p)
        return cls(d["model"], d.get("meta", {}))


def fuse(rule: tuple[str, float], proba: dict[str, float] | None, rule_weight: float) -> tuple[str, float, str]:
    if not proba:
        return rule[0], rule[1], "rules"
    scores = {a: (1 - rule_weight) * proba.get(a, 0.0) for a in BODY_ACTIONS}
    scores[rule[0]] += rule_weight * rule[1]
    best = max(scores, key=scores.get)  # type: ignore[arg-type]
    return best, scores[best], "hybrid"


@dataclass
class _PersonActions:
    extractor: ActionFeatureExtractor
    votes: deque = field(default_factory=deque)  # (t, label)
    current: str | None = None
    since_t: float = 0.0
    since_frame: int = 0
    conf: float = 0.0
    source: str = "rules"
    last_seen: float = 0.0


class BodyActionRecognizer:
    """Per-person body actions; ``update`` returns {track_id: action} and collects events."""

    def __init__(
        self,
        classifier: BodyActionClassifier | None = None,
        settings: ActionSettings | None = None,
        mode: str = "hybrid",
    ) -> None:
        self.clf = classifier
        self.s = settings or ActionSettings()
        self.mode = mode  # rules | classifier | hybrid
        self.people: dict[int, _PersonActions] = {}
        self.events: list[ActivityEvent] = []

    def classify(self, x: dict[str, float]) -> tuple[str, float, str]:
        rule = rule_action(x)
        if self.mode == "rules" or self.clf is None:
            return rule[0], rule[1], "rules"
        proba = self.clf.proba(x)
        if self.mode == "classifier":
            best = max(proba, key=proba.get)  # type: ignore[arg-type]
            return best, proba[best], "classifier"
        return fuse(rule, proba, self.s.rule_weight)

    def _close(self, pid: int, st: _PersonActions, t: float, frame: int) -> None:
        if st.current is None or t - st.since_t < self.s.min_segment_s:
            return
        self.events.append(
            ActivityEvent(
                activity_label=st.current,
                confidence=st.conf,
                start_frame=st.since_frame,
                end_frame=frame,
                participants=[f"person_{pid}"],
                evidence=[f"t={st.since_t:.1f}-{t:.1f} s"],
                source=st.source,
                domain="body",
            )
        )

    def update(self, persons: list[PersonState], t: float, frame: int = 0) -> dict[int, str]:
        out: dict[int, str] = {}
        for p in persons:
            st = self.people.setdefault(p.track_id, _PersonActions(ActionFeatureExtractor(self.s)))
            st.last_seen = t
            r = st.extractor.update(t, p.pose, p.bbox)
            if r is None:
                continue
            label, conf, source = self.classify(r[1])
            if label in LEG_ACTIONS + ("bending", "lying_down") and {"hips", "legs"} & set(
                missing_parts(p.pose, self.s.min_conf)
            ):  # only the upper body in view (e.g. sitting close to the camera): stated, not guessed
                label, conf, source = "unclear", 0.0, "visibility"
            st.votes.append((t, label))
            while st.votes and t - st.votes[0][0] > self.s.smooth_s:
                st.votes.popleft()
            winner = Counter(lbl for _, lbl in st.votes).most_common(1)[0][0]
            if label == "falling":  # short and important: never smoothed away
                winner = label
            if winner != st.current:
                self._close(p.track_id, st, t, frame)
                st.current, st.since_t, st.since_frame = winner, t, frame
            st.conf, st.source = conf, source
            out[p.track_id] = winner
        for pid in [pid for pid in self.people if pid not in {p.track_id for p in persons}]:
            st = self.people[pid]
            if t - st.last_seen > 2.0:
                self._close(pid, st, t, frame)
                del self.people[pid]
        return out

    def current(self) -> dict[int, str]:
        return {pid: st.current for pid, st in self.people.items() if st.current}


def smooth_labels(times: list[float], labels: list[str], smooth_s: float) -> list[str]:
    """The same majority vote as :class:`BodyActionRecognizer`, for a whole sequence at once."""
    votes: deque = deque()
    out = []
    for t, label in zip(times, labels, strict=True):
        votes.append((t, label))
        while votes and t - votes[0][0] > smooth_s:
            votes.popleft()
        out.append(label if label == "falling" else Counter(lbl for _, lbl in votes).most_common(1)[0][0])
    return out


def recognize_sequence(
    frames: list, clf: BodyActionClassifier | None, settings: ActionSettings | None = None
) -> dict[str, Any]:
    """Batch version for evaluation (one person): ground truth and smoothed predictions per mode."""
    s = settings or ActionSettings()
    ex = ActionFeatureExtractor(s)
    times, feats, truth = [], [], []
    for f in frames:
        r = ex.update(f.t, f.keypoints, f.bbox) if f.keypoints is not None else None
        if r is not None:
            times.append(f.t)
            feats.append(r[1])
            truth.append(SKELETON_LABELS.get(f.label))
    rules = [rule_action(x) for x in feats]
    pred = {"rules": [r[0] for r in rules]}
    if clf is not None and feats:
        P = clf.model.predict_proba(np.asarray([vector(x) for x in feats]))
        classes = [str(c) for c in clf.model.classes_]
        pred["classifier"] = [classes[int(np.argmax(p))] for p in P]
        pred["hybrid"] = [
            fuse(r, dict(zip(classes, p, strict=True)), s.rule_weight)[0] for r, p in zip(rules, P, strict=True)
        ]
    return {"truth": truth, "pred": {m: smooth_labels(times, v, s.smooth_s) for m, v in pred.items()}}


def frame_dataset(frames: list) -> tuple[list[list[float]], list[str]]:
    """Features and labels of one scripted SYNTHETIC skeleton sequence (transitions skipped)."""
    ex = ActionFeatureExtractor()
    X, y = [], []
    for f in frames:
        r = ex.update(f.t, f.keypoints, f.bbox) if f.keypoints is not None else None
        label = SKELETON_LABELS.get(f.label)
        if r is not None and label is not None and not math.isnan(r[1]["torso_deg"]):
            X.append(vector(r[1]))
            y.append(label)
    return X, y
