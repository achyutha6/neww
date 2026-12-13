"""Live overlay: skeletons coloured by fall state, the state and countdown, the banner."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from hbu.assist.overlay import _text
from hbu.pose.keypoints import SKELETON_EDGES
from hbu.schemas import PersonState

GREEN, ORANGE, RED, GREY = (80, 200, 80), (0, 165, 255), (40, 40, 230), (170, 170, 170)
HAND_OBJECT = (160, 90, 20)  # BGR blue chip: what the hand is doing with an object (task lane)
STATE_COLOUR = {
    "MONITORING": GREEN,
    "RECOVERED": GREEN,
    "CANCELLED_BY_USER": GREEN,
    "POSSIBLE_FALL": ORANGE,
    "CONFIRMED_DOWN": ORANGE,
    "CHECK_IN": ORANGE,
    "PRE_ALARM": RED,
    "ALARM": RED,
    "PERSON_LOST": RED,
}


def draw_skeleton(img: np.ndarray, kps: np.ndarray, colour: tuple[int, int, int], min_conf: float = 0.3) -> None:
    k = np.asarray(kps)
    for a, b in SKELETON_EDGES:
        if k[a, 2] >= min_conf and k[b, 2] >= min_conf:
            cv2.line(img, (int(k[a, 0]), int(k[a, 1])), (int(k[b, 0]), int(k[b, 1])), colour, 2, cv2.LINE_AA)
    for x, y, c in k:
        if c >= min_conf:
            cv2.circle(img, (int(x), int(y)), 3, colour, -1, cv2.LINE_AA)


def draw_live(img: np.ndarray, persons: list[PersonState], status: dict[str, Any]) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    by_id = {p["person_id"]: p for p in status.get("persons", [])}
    for p in persons:
        state = by_id.get(p.track_id, {}).get("state", "MONITORING")
        colour = STATE_COLOUR.get(state, GREY)
        if p.pose is not None:
            draw_skeleton(out, p.pose, colour)
        x1, y1 = int(p.bbox.x1), int(p.bbox.y1)
        info = by_id.get(p.track_id, {})
        action = (info.get("activity") or info.get("action") or "").replace("_", " ") or None
        label = f"#{p.track_id} {state}" + (f" | {action}" if action else "")
        _text(out, label, (x1, max(14, y1 - 4)), 0.45, (255, 255, 255), 1, bg=colour)
        hand_object = status.get("hand_object")
        if hand_object and p is persons[0]:  # the task lane reports the main hand-object action
            _text(out, hand_object, (x1, max(34, y1 + 16)), 0.45, (255, 255, 255), 1, bg=HAND_OBJECT)

    state = status.get("state", "MONITORING")
    bar = STATE_COLOUR.get(state, GREY)
    cv2.rectangle(out, (0, 0), (w, 30), (30, 30, 30), -1)
    _text(out, state.replace("_", " "), (8, 21), 0.6, bar, 2)
    cd = status.get("countdown_s")
    if cd is not None:
        _text(out, f"{status.get('next_step', 'next')} in {cd:.0f} s", (230, 21), 0.55, (255, 255, 255), 1)
    if status.get("time_scale", 1.0) != 1.0:
        _text(out, f"TEST CLOCK x{status['time_scale']:g}", (w - 160, 21), 0.5, (0, 255, 255), 1)

    banner = status.get("banner", {})
    if banner.get("text"):
        colour = RED if banner.get("level") == "alarm" else ORANGE
        cv2.rectangle(out, (0, h - 44), (w, h), colour, -1)
        _text(out, banner["text"], (10, h - 16), 0.6, (255, 255, 255), 2)
    y = 50
    for warning in status.get("warnings", []):
        _text(out, f"! {warning}", (8, y), 0.5, (0, 255, 255), 1, bg=(30, 30, 30))
        y += 22
    return out
