"""Pose geometry, time-based posture features and the pose estimators (SYNTHETIC skeletons)."""

import numpy as np
import pytest

from hbu.pose import MockPoseEstimator, PoseFeatureTracker, body_geometry
from hbu.pose.keypoints import L_HIP, L_SHOULDER, R_HIP, R_SHOULDER
from hbu.schemas import BBox, PersonState
from hbu.synthetic.skeleton import POSES, SkeletonScript, keypoints


def test_torso_angle_and_centre():
    stand = body_geometry(keypoints(POSES["stand"]), None)
    lie = body_geometry(keypoints(POSES["lie"]), None)
    bend = body_geometry(keypoints(POSES["bend"]), None)
    assert stand.valid and stand.torso_deg < 2 and lie.torso_deg == pytest.approx(90, abs=2)
    assert bend.torso_deg == pytest.approx(100, abs=2)
    assert lie.centre[1] > stand.centre[1] + 200  # y grows downward
    assert stand.head is not None and stand.chest is not None and len(stand.wrists) == 2


def test_box_fallback_when_the_torso_is_not_visible():
    k = keypoints(POSES["lie"])
    k[[L_SHOULDER, R_SHOULDER, L_HIP, R_HIP], 2] = 0.0
    g = body_geometry(k, BBox(0, 380, 400, 460))
    assert g.valid and g.from_box and g.torso_deg == 90
    assert not body_geometry(k, None).valid


def _features(script: SkeletonScript):
    tr = PoseFeatureTracker()
    return [tr.update(f.t, f.keypoints, f.bbox) for f in script.frames]


@pytest.mark.parametrize("fps", [3, 15])
def test_fast_fall_vs_lying_down_slowly(fps):
    fall = _features(SkeletonScript(fps).hold(3, "stand").to("lie", 0.7, "falling").hold(2, "lie"))
    slow = _features(SkeletonScript(fps).hold(3, "stand").to("sit_floor", 2, "s").to("lie", 3, "l").hold(2, "lie"))
    assert fall[-1].has_reference and fall[-1].centre_drop == pytest.approx(0.6, abs=0.08)
    assert max(f.drop_speed for f in fall) > 0.8
    assert max(f.drop_speed for f in slow) < 0.4  # lying down on purpose is slow


def test_motion_is_measured_in_body_heights_per_second():
    still = _features(SkeletonScript(15).hold(3, "stand").to("lie", 0.7, "f").hold(6, "lie"))
    moving = _features(SkeletonScript(15).hold(3, "stand").to("lie", 0.7, "f").hold(6, "lie", wiggle=25))
    assert still[-1].motion < 0.05 < 0.1 < moving[-1].motion


def test_mock_estimator_and_attach():
    k = keypoints(POSES["stand"])
    est = MockPoseEstimator([[(7, k)], None])
    people = est.estimate(None)
    assert people[0].track_id == 7 and people[0].pose.shape == (17, 3)
    assert est.estimate(None) == [] and est.estimate(None) == []
    est.reset()
    other = PersonState(1, people[0].bbox)
    est.attach(None, [other])
    assert other.pose is not None


@pytest.mark.slow
def test_yolo_pose_on_a_real_photo(cfg):
    import cv2
    import ultralytics

    from hbu.perception.detector_tracker import ModelUnavailableError
    from hbu.pose import YoloPoseEstimator

    img = cv2.imread(str(next(iter(ultralytics.__path__)) + "/assets/bus.jpg"))
    try:
        people = YoloPoseEstimator(cfg).estimate(img)
    except ModelUnavailableError as exc:
        pytest.skip(str(exc))
    assert people and all(p.pose.shape == (17, 3) for p in people)
    assert np.isfinite(body_geometry(people[0].pose, people[0].bbox).torso_deg)
