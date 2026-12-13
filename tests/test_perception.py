from pathlib import Path

import numpy as np
import pytest

from hbu.config import TrackerCfg
from hbu.perception.detector_tracker import MockDetectorTracker
from hbu.perception.hand_pose import MockHandEstimator, associate_hands, classify_hand_pose, make_hand_state
from hbu.perception.stage import RealPerceptionStage, SyntheticPerceptionStage
from hbu.perception.tracking import TrackManager
from hbu.perception.vocabulary import ObjectVocabulary
from hbu.schemas import BBox, Detection, FrameContext, PersonState
from hbu.synthetic import generate_tea_scenario
from hbu.synthetic.hand_model import make_hand


@pytest.fixture
def vocab(cfg):
    return ObjectVocabulary.from_file(cfg.path(cfg.vocabulary_file))


def test_vocabulary_maps_kettle_proxy(vocab):
    assert vocab.map("bottle") == "kettle"
    assert vocab.map("Bowl") == "container"
    assert vocab.map("wine glass") == "cup"
    assert vocab.map("toaster") == "toaster"  # passthrough
    assert vocab.needs_confirmation("kettle", "bottle")
    assert not vocab.needs_confirmation("cup", "cup")
    assert vocab.confirm_name("kettle", ["a red Kettle", "cup"]) == "kettle"
    assert vocab.confirm_name("kettle", ["cup"]) is None
    assert vocab.is_hot("kettle") and not vocab.is_hot("cup") and vocab.is_hot("cup", {"pour"})
    assert "table" not in vocab.object_names


def test_track_velocity_and_ghost_persistence():
    tm = TrackManager(TrackerCfg(ghost_frames=3, velocity_frames=2))
    for f in range(5):
        tm.update([Detection("cup", 0.9, BBox(10 + 4 * f, 10, 30 + 4 * f, 30), track_id=1)], f, (640, 480))
    t = tm.get(1)
    assert t.velocity[0] == pytest.approx(4.0)
    assert t.speed == pytest.approx(4.0 / 800.0)
    for f in range(5, 8):
        tm.update([], f, (640, 480))
        assert tm.get(1) is not None and tm.get(1).ghost
    tm.update([], 9, (640, 480))
    assert tm.get(1) is None


def test_fallback_iou_tracker_keeps_ids():
    tm = TrackManager(TrackerCfg())
    tm.update(
        [Detection("cup", 0.9, BBox(0, 0, 20, 20)), Detection("spoon", 0.9, BBox(100, 0, 120, 10))], 0, (640, 480)
    )
    ids0 = {t.label: t.track_id for t in tm.active()}
    tm.update(
        [Detection("spoon", 0.9, BBox(102, 0, 122, 10)), Detection("cup", 0.9, BBox(1, 1, 21, 21))], 1, (640, 480)
    )
    ids1 = {t.label: t.track_id for t in tm.active()}
    assert ids0 == ids1


def test_predict_extrapolates_between_detections():
    tm = TrackManager(TrackerCfg(velocity_frames=1))
    tm.update([Detection("cup", 0.9, BBox(0, 0, 10, 10), 1)], 0, (640, 480))
    tm.update([Detection("cup", 0.9, BBox(5, 0, 15, 10), 1)], 1, (640, 480))
    (t,) = tm.predict(3)
    assert t.bbox.x1 == pytest.approx(15.0)


@pytest.mark.parametrize("pose", ["open", "fist", "pinch", "point"])
@pytest.mark.parametrize("angle", [0, -90, 135, 180])
def test_pose_classifier_on_generated_hands(pose, angle):
    lm = make_hand((200, 200), pose, 30, angle)
    assert classify_hand_pose(lm) == pose


def test_hand_person_association(cfg):
    lm_in = make_hand((60, 60), "open", 20, 0)
    lm_far = make_hand((600, 400), "open", 20, 0)
    hands = [make_hand_state(0, "right", lm_in, cfg.hands), make_hand_state(1, "left", lm_far, cfg.hands)]
    p = PersonState(5, BBox(0, 0, 150, 300))
    associate_hands(hands, [p])
    assert hands[0].person_id == 5 and hands[1].person_id is None
    assert p.hands == [hands[0]]


def test_real_stage_with_mocks_and_stride(cfg, vocab):
    script = {f: [("person", [0, 0, 200, 400], 1), ("bottle", [250 + f, 100, 300 + f, 200], 2)] for f in range(6)}
    det = MockDetectorTracker(script, vocab)
    hands = MockHandEstimator(cfg.hands, {f: [("right", make_hand((100, 200), "fist", 25, -90))] for f in range(6)})
    stage = RealPerceptionStage(cfg.updated({"perception": {"detect_stride": 2}}), det, hands, vocab)
    stage.start(None, None)
    frame = np.zeros((480, 640, 3), np.uint8)
    for f in range(6):
        ctx = FrameContext(f, f / 15, (640, 480))
        stage.process(ctx, frame)
    assert det.calls == 3
    assert [o.label for o in ctx.objects] == ["kettle"]

    # real-time intervals (the live lane): detection at most every 0.4 s, whatever the frame rate
    det.calls = 0
    stage = RealPerceptionStage(cfg.updated({"perception": {"detect_interval_s": 0.4}}), det, hands, vocab)
    stage.start(None, None)
    for f, t in enumerate([0.0, 0.1, 0.2, 0.45, 0.5, 0.9]):
        stage.process(FrameContext(f % 6, t, (640, 480)), frame)
    assert det.calls == 3  # at 0.0, 0.45 and 0.9 s
    assert ctx.persons[0].hands[0].pose_label == "fist"


def test_synthetic_stage_replays_ground_truth(cfg, vocab):
    sc = generate_tea_scenario("normal")
    stage = SyntheticPerceptionStage(cfg, vocab, sc)
    stage.start(None, None)
    ctx = FrameContext(100, 100 / sc.fps, (640, 480))
    stage.process(ctx, None)
    labels = {o.label for o in ctx.objects}
    assert {"kettle", "cup", "spoon", "container"} <= labels
    assert len(ctx.persons) == 1 and len(ctx.hands) == 1
    assert ctx.ground_truth["activity"] == sc.frames[100].activity


def test_synthetic_sidecar_loading(cfg, vocab, tea_sample: Path):
    stage = SyntheticPerceptionStage(cfg, vocab)
    stage.start(str(tea_sample), None)
    assert stage.scenario is not None and stage.scenario.variant == "normal"


@pytest.mark.slow
def test_real_yolo_on_sample_image(cfg, vocab):
    """Real YOLOv8n + ByteTrack on the ultralytics bundled image (downloads weights)."""
    import cv2
    import ultralytics

    from hbu.perception.detector_tracker import YoloDetectorTracker

    img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    det = YoloDetectorTracker(cfg, vocab)
    out = det.detect(img, 0)
    assert any(d.label == "person" for d in out)
    assert all(d.track_id is not None for d in out)


@pytest.mark.slow
def test_real_mediapipe_runs(cfg):
    from hbu.perception.hand_pose import MediaPipeHandEstimator

    est = MediaPipeHandEstimator(cfg.hands, cfg.path(cfg.hands.model_path))
    hands = est.estimate(np.zeros((240, 320, 3), np.uint8), 0, 0.0)
    est.close()
    assert hands == []
