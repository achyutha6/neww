"""Visual feedback: boxes + track IDs, hand skeletons, interaction lines, activity label,
caption bar, highlighted guidance targets and a live task checklist side panel."""

from __future__ import annotations

import textwrap

import cv2
import numpy as np

from hbu.config import OverlayCfg
from hbu.pose.keypoints import SKELETON_EDGES
from hbu.schemas import FrameContext, Priority

HAND_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]

RELATION_COLORS = {
    "near": (0, 200, 255),
    "touching": (0, 165, 255),
    "holding": (0, 220, 0),
    "pointing_at": (255, 120, 0),
    "using": (200, 0, 200),
}
STEP_MARKS = {
    "done": ("[x]", (0, 170, 0)),
    "done_late": ("[x]", (0, 140, 230)),
    "current": ("[>]", (255, 255, 255)),
    "upcoming": ("[ ]", (170, 170, 170)),
    "missed": ("[!]", (60, 60, 255)),
    "skipped_optional": ("[-]", (150, 150, 150)),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_skeleton(img: np.ndarray, kps: np.ndarray, colour: tuple[int, int, int], min_conf: float = 0.3) -> None:
    k = np.asarray(kps)
    for a, b in SKELETON_EDGES:
        if k[a, 2] >= min_conf and k[b, 2] >= min_conf:
            cv2.line(img, (int(k[a, 0]), int(k[a, 1])), (int(k[b, 0]), int(k[b, 1])), colour, 2, cv2.LINE_AA)
    for x, y, c in k:
        if c >= min_conf:
            cv2.circle(img, (int(x), int(y)), 3, colour, -1, cv2.LINE_AA)


def _color_for(label: str) -> tuple[int, int, int]:
    h = sum(ord(c) * (i + 7) for i, c in enumerate(label))
    return (60 + h % 180, 60 + (h // 7) % 180, 60 + (h // 49) % 180)


def _text(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float,
    color: tuple[int, int, int] = (255, 255, 255),
    thick: int = 1,
    bg: tuple[int, int, int] | None = None,
) -> None:
    text = text.encode("ascii", "replace").decode()
    if bg is not None:
        (w, h), b = cv2.getTextSize(text, FONT, scale, thick)
        cv2.rectangle(img, (org[0] - 2, org[1] - h - 3), (org[0] + w + 2, org[1] + b), bg, -1)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


class Overlay:
    def __init__(self, cfg: OverlayCfg, fps: float = 15.0, caption_seconds: float = 4.0) -> None:
        self.cfg = cfg
        self.fps = fps
        self.caption_frames = int(caption_seconds * fps)
        self.reset()

    def reset(self) -> None:
        self._caption = ""
        self._caption_until = -1
        self._caption_priority = 0
        self._highlight: list[int] = []
        self._highlight_until = -1
        self._alert_until = -1

    # ------------------------------------------------------------------ parts
    def _update_state(self, ctx: FrameContext) -> None:
        for fb in ctx.feedback:
            if "visual" not in fb.modalities and fb.modalities:
                continue
            if ctx.frame_idx >= self._caption_until or fb.priority >= self._caption_priority:
                self._caption = fb.text
                self._caption_priority = int(fb.priority)
                self._caption_until = ctx.frame_idx + self.caption_frames
            hl = fb.overlay_instructions.get("highlight")
            if hl:
                self._highlight = list(hl)
                self._highlight_until = ctx.frame_idx + self.caption_frames
            if fb.priority >= Priority.SAFETY:
                self._alert_until = ctx.frame_idx + self.caption_frames

    def _draw_scene(self, img: np.ndarray, ctx: FrameContext) -> None:
        s = self.cfg.font_scale
        for p in ctx.persons:
            b = p.bbox
            cv2.rectangle(img, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (200, 200, 200), 1)
            if p.pose is not None:  # body keypoints (pose.enabled)
                draw_skeleton(img, p.pose, (80, 200, 80))
            _text(
                img, f"person #{p.track_id}", (int(b.x1) + 3, int(b.y1) + 14), s * 0.9, (230, 230, 230), bg=(60, 60, 60)
            )
        highlighted = set(self._highlight) if ctx.frame_idx <= self._highlight_until else set()
        shown = sorted(ctx.objects, key=lambda o: (o.ghost, -o.conf))  # the table too, as in the reference image
        for o in shown[: max(0, self.cfg.max_object_labels)]:  # clutter cap, most confident first
            b = o.bbox
            color = _color_for(o.label)
            thick = 1 if o.ghost else 2
            if o.track_id in highlighted:
                cv2.rectangle(img, (int(b.x1) - 4, int(b.y1) - 4), (int(b.x2) + 4, int(b.y2) + 4), (0, 255, 255), 3)
            cv2.rectangle(img, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), color, thick)
            name = o.spoken_label
            if o.confirmed_label is None and o.raw_label and o.raw_label != o.label:
                name = f"{o.spoken_label}? ({o.raw_label})"
            _text(
                img, f"#{o.track_id} {name}", (int(b.x1), max(12, int(b.y1) - 4)), s * 0.85, (255, 255, 255), bg=color
            )
        if self.cfg.draw_hands:
            for h in ctx.hands:
                lm = h.landmarks[:, :2].astype(int)
                for i, j in HAND_EDGES:
                    cv2.line(img, tuple(lm[i]), tuple(lm[j]), (255, 255, 255), 2)
                for k in range(21):
                    cv2.circle(img, tuple(lm[k]), 2, (0, 0, 255) if k in (4, 8, 12, 16, 20) else (0, 120, 255), -1)
                _text(
                    img,
                    f"{h.side} {h.pose_label}",
                    (int(h.bbox.x1), int(h.bbox.y2) + 14),
                    s * 0.8,
                    (255, 255, 255),
                    bg=(90, 50, 20),
                )
        if self.cfg.draw_interactions:
            hands = {h.key: h for h in ctx.hands}
            for it in ctx.interactions:
                obj = ctx.object_by_id(it.object_id)
                hand = hands.get(it.hand_key or "")
                if obj is None or hand is None:
                    continue
                color = RELATION_COLORS.get(it.relation, (200, 200, 200))
                p1 = tuple(int(v) for v in hand.palm_center)
                p2 = tuple(int(v) for v in obj.bbox.center)
                cv2.line(img, p1, p2, color, 2)
                mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
                _text(img, f"{it.relation} {it.confidence:.2f}", mid, s * 0.8, (0, 0, 0), bg=color)

    def _draw_status(self, img: np.ndarray, ctx: FrameContext) -> None:
        s = self.cfg.font_scale
        w = img.shape[1]
        cv2.rectangle(img, (0, 0), (w, 24), (30, 30, 30), -1)
        act = ctx.activity
        label = (
            f"Activity: {act.activity_label.replace('_', ' ')} ({act.confidence:.2f}, {act.source})"
            if act
            else "Activity: -"
        )
        _text(img, label, (6, 17), s * 1.05, (255, 255, 255), 1)
        _text(img, f"t={ctx.timestamp:5.1f}s  f={ctx.frame_idx}", (w - 150, 17), s * 0.9, (180, 180, 180))
        if ctx.frame_idx <= self._alert_until:
            cv2.rectangle(img, (0, 0), (w - 1, img.shape[0] - 1), (0, 0, 255), 6)
        if self._caption and ctx.frame_idx <= self._caption_until:
            h = img.shape[0]
            lines = textwrap.wrap(self._caption, width=max(30, int(w / (11 * s / 0.5))))[:2]
            bar_h = 12 + 22 * len(lines)
            bg = (0, 0, 170) if self._caption_priority >= Priority.SAFETY else (40, 40, 40)
            overlay = img.copy()
            cv2.rectangle(overlay, (0, h - bar_h), (w, h), bg, -1)
            cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
            for k, line in enumerate(lines):
                _text(img, line, (10, h - bar_h + 24 + 22 * k), s * 1.2, (255, 255, 255), 1)

    def _side_panel(self, ctx: FrameContext, height: int) -> np.ndarray:
        pw = self.cfg.side_panel_width
        panel = np.full((height, pw, 3), (35, 35, 35), np.uint8)
        s = self.cfg.font_scale
        y = 24
        task = ctx.task
        if task is not None:
            _text(panel, task.title, (10, y), s * 1.15, (255, 255, 255), 1)
            y += 10
            cv2.line(panel, (10, y), (pw - 10, y), (90, 90, 90), 1)
            y += 22
            for st in task.steps:
                mark, color = STEP_MARKS.get(st.status, ("[ ]", (170, 170, 170)))
                title = st.title + (" (optional)" if st.optional else "")
                for k, line in enumerate(textwrap.wrap(title, 26)):
                    _text(panel, (mark + " " if k == 0 else "    ") + line, (10, y), s * 0.95, color)
                    y += 18
                y += 4
            if task.finished:
                _text(panel, "Routine complete", (10, y + 6), s * 1.0, (0, 200, 0))
                y += 26
            for issue in task.issues[-2:]:
                for line in textwrap.wrap("! " + issue.get("message", ""), 30)[:3]:
                    _text(panel, line, (10, y), s * 0.85, (80, 160, 255))
                    y += 16
            y += 8
        else:
            _text(panel, "No task routine active", (10, y), s, (200, 200, 200))
            y += 30
        if ctx.semantic is not None:
            cv2.line(panel, (10, y), (pw - 10, y), (90, 90, 90), 1)
            y += 18
            _text(panel, f"VLM ({ctx.semantic.backend}):", (10, y), s * 0.9, (200, 200, 120))
            y += 16
            for line in textwrap.wrap(ctx.semantic.text, 32)[:5]:
                _text(panel, line, (10, y), s * 0.8, (220, 220, 220))
                y += 15
        if ctx.perception_source == "synthetic":
            _text(panel, "synthetic perception", (10, height - 10), s * 0.8, (120, 120, 120))
        return panel

    # ------------------------------------------------------------------ public
    def draw(self, frame: np.ndarray, ctx: FrameContext) -> np.ndarray:
        self._update_state(ctx)
        img = frame.copy()
        self._draw_scene(img, ctx)
        self._draw_status(img, ctx)
        if self.cfg.side_panel:
            img = np.hstack([img, self._side_panel(ctx, img.shape[0])])
        return img
