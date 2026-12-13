"""Pure spatial-relation functions between hands, persons and objects.

Distances are normalised by the frame diagonal so thresholds do not depend on
resolution.
"""

from __future__ import annotations

import math

import numpy as np

from hbu.schemas import BBox, HandState


def normalized_center_distance(a: BBox, b: BBox, diag: float) -> float:
    return a.distance_to(b) / diag if diag > 0 else 0.0


def normalized_gap(a: BBox, b: BBox, diag: float) -> float:
    """Edge-to-edge distance (0 when boxes overlap), normalised."""
    return a.gap_to(b) / diag if diag > 0 else 0.0


def relative_position(a: BBox, b: BBox) -> str:
    """Where ``a`` is relative to ``b`` in the image: left of / right of / above / below / overlapping."""
    if a.iou(b) > 0.3 or b.contains(a) or a.contains(b):
        return "overlapping"
    (ax, ay), (bx, by) = a.center, b.center
    dx, dy = ax - bx, ay - by
    if abs(dx) >= abs(dy):
        return "right of" if dx > 0 else "left of"
    return "below" if dy > 0 else "above"


def containment(inner: BBox, outer: BBox) -> float:
    """Fraction of ``inner`` lying inside ``outer``."""
    return inner.overlap_ratio(outer)


def is_above(a: BBox, b: BBox, diag: float, max_gap: float) -> bool:
    """``a`` sits above ``b`` (higher center) and close to it."""
    return (
        a.center[1] < b.center[1]
        and normalized_gap(a, b, diag) <= max_gap
        and (min(a.x2, b.x2) - max(a.x1, b.x1) > -0.5 * max(a.width, b.width))
    )


def min_fingertip_distance(hand: HandState, box: BBox) -> float:
    """Smallest pixel distance from any fingertip landmark to the box (0 if inside)."""
    return min(box.distance_to_point(x, y) for x, y in hand.fingertip_points)


def grasp_point(hand: HandState) -> tuple[float, float]:
    """Where a grasped object would be: thumb/index midpoint for a pinch, else the curled fingertips."""
    lm = hand.landmarks
    if hand.pose_label == "pinch":
        p = (lm[4, :2] + lm[8, :2]) / 2.0
    else:
        p = lm[[8, 12, 16, 20], :2].mean(axis=0)
    return (float(p[0]), float(p[1]))


def hand_overlap(hand: HandState, box: BBox) -> float:
    """Fraction of the hand box covered by the object box."""
    return hand.bbox.overlap_ratio(box)


def pointing_alignment(hand: HandState, box: BBox) -> float:
    """Cosine between the index-finger direction and the direction to the object (1 = aligned)."""
    lm = hand.landmarks
    finger = lm[8, :2] - lm[5, :2]
    to_obj = np.asarray(box.center) - lm[8, :2]
    nf, no = np.linalg.norm(finger), np.linalg.norm(to_obj)
    if nf < 1e-6 or no < 1e-6:
        return 0.0
    return float(np.dot(finger, to_obj) / (nf * no))


def user_side(dx_image: float, viewpoint: str = "facing", mirrored: bool = False) -> str:
    """Translate an image-space horizontal offset into the user's left/right.

    * ``facing``: the camera faces the user (third-person). The user's right is the image left,
      unless the image is mirrored (selfie view).
    * ``egocentric``: the camera looks from the user's viewpoint; image right is the user's right.
    """
    right_is_positive = viewpoint == "egocentric" or mirrored
    if abs(dx_image) < 1e-6:
        return "in front of you"
    positive = dx_image > 0
    return "on your right" if positive == right_is_positive else "on your left"


def direction_phrase(
    from_xy: tuple[float, float],
    target: BBox,
    diag: float,
    viewpoint: str = "facing",
    mirrored: bool = False,
    near: float = 0.06,
) -> str:
    """Short guidance phrase such as 'on your right' or 'right in front of you'."""
    tx, ty = target.center
    dx, dy = tx - from_xy[0], ty - from_xy[1]
    if math.hypot(dx, dy) / diag < near:
        return "right next to your hand"
    if abs(dx) / diag < near:
        return "in front of you"
    return user_side(dx, viewpoint, mirrored)
