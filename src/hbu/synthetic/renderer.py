"""Draw simulated tea / medicine scene frames (simple shapes, clearly synthetic)."""

from __future__ import annotations

import cv2
import numpy as np

from hbu.synthetic.tea_scenario import Scenario, SimFrame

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

COLORS = {
    "wall": (205, 222, 232),
    "table": (70, 110, 150),
    "table_edge": (50, 80, 115),
    "skin": (150, 185, 225),
    "shirt": (150, 110, 70),
    "kettle": (90, 90, 95),
    "cup": (245, 245, 245),
    "tea": (40, 90, 150),
    "water": (220, 190, 140),
    "spoon": (200, 200, 205),
    "caddy": (60, 140, 60),
    "sugar": (235, 235, 235),
    "jug": (215, 180, 120),
    "pill_bottle": (40, 120, 210),
    "pill": (250, 250, 250),
    "toothbrush": (60, 170, 240),
    "bristles": (245, 245, 245),
}


def _rect(img: np.ndarray, box: list[float], color: tuple[int, int, int], thick: int = -1) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)


def _rotated_rect(
    img: np.ndarray, cx: float, cy: float, w: float, h: float, angle: float, color: tuple[int, int, int]
) -> np.ndarray:
    pts = cv2.boxPoints(((cx, cy), (w, h), angle)).astype(np.int32)
    cv2.fillPoly(img, [pts], color)
    return pts


def render_frame(frame: SimFrame, width: int, height: int) -> np.ndarray:
    img = np.full((height, width, 3), COLORS["wall"], np.uint8)
    objs = {o["identity"]: o for o in frame.objects}
    r = frame.render
    # Table.
    t = objs["table"]["bbox"]
    _rect(img, t, COLORS["table"])
    cv2.line(img, (0, int(t[1])), (width, int(t[1])), COLORS["table_edge"], 3)
    # Person: torso, head, arm to the wrist.
    hx, hy, hr = r["head"]
    sh = r["shoulder"]
    cv2.rectangle(img, (int(hx - 95), int(hy + hr)), (int(hx + 95), int(t[1]) + 5), COLORS["shirt"], -1)
    cv2.circle(img, (int(hx), int(hy)), int(hr), COLORS["skin"], -1)
    cv2.circle(img, (int(hx - 15), int(hy - 8)), 4, (40, 40, 40), -1)
    cv2.circle(img, (int(hx + 15), int(hy - 8)), 4, (40, 40, 40), -1)
    cv2.ellipse(img, (int(hx), int(hy + 22)), (12, 5), 0, 0, 180, (60, 60, 140), 2)
    lm = np.asarray(frame.hands[0]["landmarks"])[:, :2] if frame.hands else None

    # Objects (drawn before the hand so the hand appears in front).
    tilts = r.get("tilts", {})
    for vessel, size, color in (("kettle", (60, 80), COLORS["kettle"]), ("jug", (50, 76), COLORS["jug"])):
        if vessel not in objs:
            continue
        k = objs[vessel]["bbox"]
        kcx, kcy = (k[0] + k[2]) / 2, (k[1] + k[3]) / 2
        tilt = float(tilts.get(vessel, r.get(f"{vessel}_tilt", 0.0)))
        _rotated_rect(img, kcx, kcy, size[0], size[1], tilt, color)
        a = np.radians(tilt)
        spout = (int(kcx - 40 * np.cos(a)), int(kcy - 25 + 40 * np.sin(-a)))
        cv2.line(img, (int(kcx - 25), int(kcy)), spout, color, 8)
        if vessel == "jug":
            cv2.ellipse(img, (int(kcx + 27), int(kcy)), (9, 16), 0, -90, 90, color, 4)
        if r.get("pouring") and r.get("pour_source", "kettle") == vessel:
            c = objs["cup"]["bbox"]
            cv2.line(img, spout, (int((c[0] + c[2]) / 2), int(c[1]) + 6), COLORS["water"], 3)

    c = objs["cup"]["bbox"]
    _rect(img, c, COLORS["cup"])
    _rect(img, c, (120, 120, 120), 1)
    cv2.ellipse(img, (int(c[2]) + 2, int((c[1] + c[3]) / 2)), (7, 10), 0, -90, 90, (150, 150, 150), 3)
    fill = float(r.get("cup_fill", 0.0))
    if fill > 0:
        top = c[3] - (c[3] - c[1] - 6) * fill
        color = COLORS["tea"] if r.get("cup_tea", 0) else COLORS["water"]
        _rect(img, [c[0] + 3, top, c[2] - 3, c[3] - 3], color)

    if "tea_caddy" in objs:
        tc = objs["tea_caddy"]["bbox"]
        _rect(img, tc, COLORS["caddy"])
        cv2.putText(
            img,
            "TEA",
            (int(tc[0]) + 8, int(tc[3]) - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    if "sugar_bowl" in objs:
        sb = objs["sugar_bowl"]["bbox"]
        cv2.ellipse(
            img,
            (int((sb[0] + sb[2]) / 2), int(sb[1] + 6)),
            (int((sb[2] - sb[0]) / 2), int(sb[3] - sb[1] - 6)),
            0,
            0,
            180,
            COLORS["sugar"],
            -1,
        )
        cv2.putText(
            img, "SUGAR", (int(sb[0]) + 4, int(sb[3]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90, 90, 90), 1, cv2.LINE_AA
        )
    if "pill_bottle" in objs:
        pb = objs["pill_bottle"]["bbox"]
        cap_h = 0.22 * (pb[3] - pb[1])
        _rect(img, [pb[0], pb[1] + cap_h, pb[2], pb[3]], COLORS["pill_bottle"])
        _rect(img, [pb[0] - 2, pb[1], pb[2] + 2, pb[1] + cap_h], COLORS["pill"])
        _rect(img, [pb[0] + 3, pb[1] + 0.45 * (pb[3] - pb[1]), pb[2] - 3, pb[3] - 6], COLORS["pill"])
        cv2.putText(
            img,
            "Rx",
            (int(pb[0]) + 6, int(pb[3]) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (60, 60, 60),
            1,
            cv2.LINE_AA,
        )

    if "toothbrush" in objs:
        tb = objs["toothbrush"]["bbox"]
        y = int((tb[1] + tb[3]) / 2)
        cv2.line(img, (int(tb[0]) + 14, y), (int(tb[2]), y), COLORS["toothbrush"], 5)
        _rect(img, [tb[0], tb[1], tb[0] + 16, tb[3]], COLORS["bristles"])

    if "spoon" in objs:
        s = objs["spoon"]["bbox"]
        if r.get("spoon_vertical"):
            x = int((s[0] + s[2]) / 2)
            cv2.line(img, (x, int(s[1])), (x, int(s[3]) - 8), COLORS["spoon"], 3)
            cv2.ellipse(img, (x, int(s[3]) - 6), (5, 7), 0, 0, 360, COLORS["spoon"], -1)
        else:
            y = int((s[1] + s[3]) / 2)
            cv2.line(img, (int(s[0]) + 10, y), (int(s[2]), y), COLORS["spoon"], 3)
            cv2.ellipse(img, (int(s[0]) + 7, y), (7, 5), 0, 0, 360, COLORS["spoon"], -1)

    # Arm and hand.
    if lm is not None:
        wrist = lm[0]
        cv2.line(img, (int(sh[0]), int(sh[1])), (int(wrist[0]), int(wrist[1])), COLORS["shirt"], 18)
        hull = cv2.convexHull(lm.astype(np.int32))
        cv2.fillConvexPoly(img, hull, COLORS["skin"])
        for i, j in HAND_EDGES:
            cv2.line(img, tuple(lm[i].astype(int)), tuple(lm[j].astype(int)), (120, 150, 190), 3)
        if r.get("pill"):  # held between thumb and index fingertips
            px, py = ((lm[4] + lm[8]) / 2).astype(int)
            cv2.circle(img, (int(px), int(py)), 5, COLORS["pill"], -1)
            cv2.circle(img, (int(px), int(py)), 5, (120, 120, 120), 1)
    cv2.putText(
        img, "SYNTHETIC SCENE", (8, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA
    )
    return img


def render_scenario(scenario: Scenario) -> list[np.ndarray]:
    return [render_frame(f, scenario.width, scenario.height) for f in scenario.frames]
