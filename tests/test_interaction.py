import math

import numpy as np
import pytest

from hbu.config import InteractionCfg, MotionCfg, load_yaml
from hbu.interaction.hoi import HOIScorer
from hbu.interaction.motion import hand_motion, periodicity_score
from hbu.interaction.relations import direction_phrase, is_above, relative_position, user_side
from hbu.interaction.stage import HOIInteractionStage
from hbu.interaction.tracker import InteractionTracker
from hbu.perception.hand_pose import make_hand_state
from hbu.perception.vocabulary import ObjectVocabulary
from hbu.schemas import BBox, FrameContext, PersonState, Track
from hbu.synthetic.hand_model import make_hand


@pytest.fixture
def vocab(cfg):
    return ObjectVocabulary.from_file(cfg.path(cfg.vocabulary_file))


def test_relations():
    a, b = BBox(0, 0, 10, 10), BBox(20, 0, 30, 10)
    assert relative_position(a, b) == "left of"
    assert relative_position(b, a) == "right of"
    assert relative_position(BBox(0, -30, 10, -20), a) == "above"
    assert is_above(BBox(0, -12, 10, -2), a, 800, 0.05)
    assert not is_above(BBox(0, 12, 10, 22), a, 800, 0.05)


def test_user_side_respects_viewpoint():
    assert user_side(50, "egocentric") == "on your right"
    assert user_side(50, "facing") == "on your left"
    assert user_side(50, "facing", mirrored=True) == "on your right"
    assert direction_phrase((0, 0), BBox(-5, -5, 5, 5), 800) == "right next to your hand"


def test_periodicity_detects_circles_not_lines():
    t = np.arange(30)
    circle = np.stack([300 + 10 * np.cos(2 * math.pi * t / 10), 200 + 5 * np.sin(2 * math.pi * t / 10)], 1)
    line = np.stack([300 + 3 * t, 200 + 0.5 * t], 1)
    cfg = MotionCfg()
    assert periodicity_score(circle[:, 0] / 800, 3, 20) > 0.45
    assert periodicity_score(line[:, 0] / 800, 3, 20) == 0.0
    m_circle = hand_motion(circle, 800, 15, cfg)
    m_line = hand_motion(line, 800, 15, cfg)
    assert m_circle.periodicity >= cfg.periodicity_threshold and m_circle.circularity > 0.3
    assert m_line.periodicity < cfg.periodicity_threshold
    assert m_line.vertical > 0 and m_line.speed > m_circle.speed * 0.5


def test_stillness():
    pts = np.array([[100, 100]] * 20, dtype=float)
    m = hand_motion(pts, 800, 10, MotionCfg())
    assert m.stillness_s == pytest.approx(1.9)
    assert m.energy == 0


def _ctx(frame, hand_center, pose, cup_box, cfg, angle=-90):
    hand = make_hand_state(0, "right", make_hand(hand_center, pose, 28, angle), cfg.hands)
    person = PersonState(1, BBox(200, 0, 600, 480), hands=[hand])
    hand.person_id = 1
    cup = Track(2, "cup", cup_box)
    return FrameContext(frame, frame / 15, (640, 480), persons=[person], objects=[cup])


def test_approach_grasp_release_gives_one_start_and_one_end(cfg, vocab):
    """Hand approaches a cup, grasps it, then releases and leaves: exactly one 'started'
    and one 'ended' event, with near -> holding as a change in between."""
    stage = HOIInteractionStage(cfg, vocab)
    stage.start(None, None)
    cup = BBox(300, 300, 344, 348)
    events = []
    script = []
    for i in range(12):  # approach from far right
        script.append(((520 - i * 15, 324), "open"))
    for _ in range(12):  # grasp
        script.append(((350, 324), "fist"))
    for i in range(14):  # release and leave
        script.append(((350 + i * 20, 324), "open"))
    for f, (pos, pose) in enumerate(script):
        ctx = _ctx(f, pos, pose, cup, cfg)
        stage.process(ctx, None)
        events += [(e.kind, e.interaction.relation) for e in ctx.interaction_events]
    kinds = [k for k, _ in events]
    assert kinds.count("started") == 1
    assert kinds.count("ended") == 1
    assert ("changed", "holding") in events
    rels = [r for _, r in events]
    assert rels.index("holding") > 0


def test_flicker_is_suppressed(cfg):
    tracker = InteractionTracker(InteractionCfg(min_start_frames=3, min_end_frames=3))

    class _R:
        def __init__(self, rel):
            self.relation, self.score = rel, 0.9
            self.hand = type("H", (), {"key": "p1_right", "side": "right", "person_id": 1})()
            self.obj = type("O", (), {"track_id": 2, "display_label": "cup"})()

    seq = ["holding", "none", "holding", "none", "holding", "holding", "holding", "none", "holding"]
    all_events = []
    for f, rel in enumerate(seq):
        _, ev = tracker.update(f, [_R(rel)] if rel != "none" else [])
        all_events += ev
    assert [e.kind for e in all_events] == ["started"]


def test_using_rules_loaded_from_yaml(cfg, vocab):
    rules = load_yaml(cfg.path(cfg.interaction.rules_file))
    assert rules["using_rules"]["kettle"]["cue"] == "above_object"
    scorer = HOIScorer(cfg.interaction, rules, vocab, cfg.perception.face_region_ratio, cfg.motion.still_speed)
    hand = make_hand_state(0, "right", make_hand((330, 120), "fist", 28, -90), cfg.hands)
    person = PersonState(1, BBox(250, 20, 450, 480), hands=[hand])
    hand.person_id = 1
    cup_at_face = Track(2, "cup", BBox(290, 95, 330, 140))
    ctx = FrameContext(0, 0, (640, 480), persons=[person], objects=[cup_at_face])
    assert scorer.using_cue(ctx, hand, cup_at_face)
    raw = scorer.update(ctx)
    assert raw and raw[0].relation == "using"


def test_spoon_beats_cup_when_pinching_above_cup(cfg, vocab):
    """A pinching hand right above a cup holds the spoon, not the cup."""
    rules = load_yaml(cfg.path(cfg.interaction.rules_file))
    scorer = HOIScorer(cfg.interaction, rules, vocab, cfg.perception.face_region_ratio, cfg.motion.still_speed)
    hand = make_hand_state(0, "right", make_hand((320, 270), "pinch", 28, 180), cfg.hands)
    gx = (hand.landmarks[4, 0] + hand.landmarks[8, 0]) / 2
    gy = (hand.landmarks[4, 1] + hand.landmarks[8, 1]) / 2
    spoon = Track(3, "spoon", BBox(gx - 6, gy - 6, gx + 6, gy + 44))
    cup = Track(2, "cup", BBox(298, gy + 5, 342, gy + 53))
    # no person detected (close-up view): the hand is still analysed as a free hand
    ctx = FrameContext(0, 0, (640, 480), persons=[], objects=[cup, spoon], free_hands=[hand])
    rels = {r.obj.label: r.relation for r in scorer.update(ctx)}
    assert rels["spoon"] in ("holding", "using")
    assert rels.get("cup") in ("touching", "near")
