import json
import math

import numpy as np
import pytest

from hbu.schemas import BBox, FrameContext, HandState, Interaction, PersonState, Track
from hbu.utils.logging import to_jsonable


def test_bbox_geometry():
    a = BBox(0, 0, 10, 10)
    b = BBox(5, 5, 15, 15)
    assert a.area == 100
    assert a.center == (5, 5)
    assert a.iou(b) == pytest.approx(25 / 175)
    assert a.iou(a) == 1.0
    assert a.iou(BBox(20, 20, 30, 30)) == 0.0
    assert a.distance_to(b) == pytest.approx(math.hypot(5, 5))
    assert a.overlap_ratio(b) == pytest.approx(0.25)


def test_bbox_contains_and_point_distance():
    a = BBox(0, 0, 10, 10)
    assert a.contains((5, 5))
    assert not a.contains((11, 5))
    assert a.contains(BBox(1, 1, 9, 9))
    assert not a.contains(BBox(1, 1, 11, 9))
    assert a.distance_to_point(5, 5) == 0
    assert a.distance_to_point(13, 14) == pytest.approx(5.0)
    assert a.gap_to(BBox(13, 0, 20, 10)) == pytest.approx(3.0)


def test_bbox_roundtrip_and_points():
    b = BBox.from_points(np.array([[1, 2], [5, 9], [3, 4]]))
    assert b.to_list() == [1, 2, 5, 9]
    assert BBox.from_list(b.to_list()) == b


def test_frame_context_serialises_to_json():
    lm = np.zeros((21, 3))
    hand = HandState(0, "right", lm, BBox(0, 0, 5, 5), person_id=1)
    ctx = FrameContext(
        frame_idx=3,
        timestamp=0.2,
        frame_size=(640, 480),
        persons=[PersonState(1, BBox(0, 0, 100, 200), hands=[hand])],
        objects=[Track(7, "cup", BBox(10, 10, 20, 20))],
        interactions=[Interaction(1, "right", 7, "cup", "holding", 0.9, 1)],
    )
    text = json.dumps(to_jsonable(ctx.to_dict()))
    assert '"holding"' in text
    assert ctx.hands == [hand]
    assert ctx.diag == pytest.approx(800.0)
    assert hand.key == "p1_right"
