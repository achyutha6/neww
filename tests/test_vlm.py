import json

import numpy as np
import pytest

from hbu.config import TriggerCfg, load_yaml
from hbu.perception.hand_pose import make_hand_state
from hbu.perception.vocabulary import ObjectVocabulary
from hbu.schemas import (
    ActivityEvent,
    BBox,
    FrameContext,
    HandMotion,
    Interaction,
    InteractionEvent,
    MotionSummary,
    PersonState,
    Track,
)
from hbu.synthetic.hand_model import make_hand
from hbu.vlm.backends import BackendError, BackendUnavailable, FallbackChain, MockBackend, VLMBackend
from hbu.vlm.keyframes import KeyframeBuffer, TriggerPolicy, sharpness
from hbu.vlm.prompt_builder import PromptBuilder, TaskPromptContext, approx_tokens
from hbu.vlm.vlm_engine import VLMEngine, parse_response

LABELS = ["pouring", "adding_ingredient", "stirring", "drinking", "picking_up_object", "placing_object", "idle"]


@pytest.fixture
def vocab(cfg):
    return ObjectVocabulary.from_file(cfg.path(cfg.vocabulary_file))


@pytest.fixture
def builder(cfg, vocab):
    return PromptBuilder(
        load_yaml(cfg.path(cfg.vlm.templates_file)),
        vocab,
        LABELS,
        cfg.vlm.token_budget,
        0.5,
        cfg.interaction.near_distance,
        cfg.motion.still_speed,
        0.6,
        15.0,
    )


def tea_ctx(cfg, activity="adding_ingredient", conf=0.8, hand_speed=0.001, kettle_far=True):
    hand = make_hand_state(0, "right", make_hand((320, 270), "pinch", 28, 180), cfg.hands)
    hand.person_id = 1
    person = PersonState(1, BBox(220, 20, 470, 480), hands=[hand])
    spoon = Track(3, "spoon", BBox(314, 280, 326, 330), raw_label="spoon")
    cup = Track(2, "cup", BBox(298, 306, 342, 354), raw_label="cup")
    kettle = Track(1, "kettle", BBox(75, 225, 145, 315) if kettle_far else BBox(330, 220, 400, 300), raw_label="bottle")
    remote = Track(9, "remote", BBox(600, 440, 630, 470), raw_label="remote")
    ctx = FrameContext(100, 6.6, (640, 480), persons=[person], objects=[kettle, cup, spoon, remote])
    ctx.interactions = [Interaction(1, "right", 3, "spoon", "holding", 0.9, 80, hand_key=hand.key)]
    ctx.activity = ActivityEvent(activity, conf, 80, 100, evidence=["holding the spoon"], objects=["spoon"])
    ctx.activity_candidates = [(activity, conf), ("stirring", 0.4)]
    ctx.motion = MotionSummary(hands={hand.key: HandMotion(speed=hand_speed, energy=hand_speed**2)})
    return ctx


TEA_TASK = TaskPromptContext(
    "making tea",
    3,
    5,
    "Add sugar or milk",
    "adding sugar or milk",
    "stirring",
    ["pouring water", "adding tea"],
    ["spoon", "container"],
    {"adding_ingredient": "adding sugar or tea", "stirring": "stirring"},
)


def test_task_step_check_template_for_tea(cfg, builder):
    ctx = tea_ctx(cfg, activity="stirring")
    p = builder.build(ctx, task=TEA_TASK)
    assert p.template == "task_step_check"
    assert "making tea and is on step 3" in p.question
    assert "Hand holds a spoon near the cup" in p.question
    assert "adding sugar or milk" in p.question and "stirring" in p.question
    assert "Task: making tea, step 3 of 5" in p.text


def test_relevant_entities_only(cfg, builder):
    p = builder.build(tea_ctx(cfg), task=None)
    names = " ".join(p.entities)
    assert "spoon#3" in names and "cup#2" in names
    assert "remote" not in names  # background object dropped
    assert "kettle" not in names  # far away and not interacting


def test_proxy_object_flagged_for_confirmation(cfg, builder):
    p = builder.build(tea_ctx(cfg, kettle_far=False), recent_ids={1})
    assert "detected as 'bottle'" in p.text


def test_template_selection(cfg, builder):
    assert builder.build(tea_ctx(cfg, conf=0.3), task=None).template == "activity_verification"
    # "unclear" is no hypothesis to verify: the VLM is asked to describe instead
    assert builder.build(tea_ctx(cfg, activity="unclear", conf=0.0), task=None).template == "general_description"
    assert builder.build(tea_ctx(cfg, activity="adding_ingredient"), task=None).template == "general_description"
    ctx = tea_ctx(cfg)
    ctx.interactions = [Interaction(1, "right", 1, "kettle", "holding", 0.9, 80, hand_key="p1_right")]
    ctx.objects[0].velocity = (40.0, 0.0)
    ctx.objects[0].speed = 40 / 800
    assert builder.build(ctx, task=TEA_TASK).template == "safety_check"
    ctx = tea_ctx(cfg, activity="idle", hand_speed=0.02)
    ctx.interactions = []
    p = builder.build(ctx, task=TEA_TASK)
    assert p.template == "object_guidance" and "spoon" in p.question


def test_token_budget_and_static_baseline(cfg, vocab):
    small = PromptBuilder(load_yaml(cfg.path(cfg.vlm.templates_file)), vocab, LABELS, 260, 0.5, 0.12, 0.002, 0.6, 15)
    full = PromptBuilder(load_yaml(cfg.path(cfg.vlm.templates_file)), vocab, LABELS, 5000, 0.5, 0.12, 0.002, 0.6, 15)
    ctx = tea_ctx(cfg)
    history = [{"timestamp": 5.0, "text": "right hand started holding spoon"}]
    p_small = small.build(ctx, history, TEA_TASK)
    p_full = full.build(ctx, history, TEA_TASK)
    assert len(p_small.facts) < len(p_full.facts)
    assert any(f.startswith("Hypothesis") for f in p_small.facts)  # high-priority facts kept
    static = full.build_static()
    assert static.template == "static_baseline" and "Hypothesis" not in static.text
    assert approx_tokens(static.text) < p_full.approx_tokens


def test_parse_response_robustness():
    assert parse_response('{"activity": "stirring", "confidence": 0.8}')["activity"] == "stirring"
    assert parse_response('Sure! ```json\n{"activity": "pouring"}\n``` done')["activity"] == "pouring"
    assert parse_response("noise {'activity': 'drinking'} trailing")["activity"] == "drinking"
    assert parse_response("The person is stirring tea.") == {"description": "The person is stirring tea."}
    assert parse_response("") == {"description": ""}


class _Failing(VLMBackend):
    name = "broken"

    def describe(self, images, prompt, max_tokens, system=""):
        raise BackendError("boom")


class _NoKey(VLMBackend):
    name = "nokey"

    def available(self):
        return False

    def describe(self, images, prompt, max_tokens, system=""):
        raise AssertionError("must not be called")


class _Unavailable(VLMBackend):
    name = "gone"

    def describe(self, images, prompt, max_tokens, system=""):
        raise BackendUnavailable("no weights")


def test_fallback_chain():
    chain = FallbackChain([_NoKey(), _Unavailable(), _Failing(), MockBackend()])
    text, name = chain.describe([], "Hypothesis: stirring (0.70)\nObjects: spoon#3; cup#2", 100)
    assert name == "mock" and json.loads(text)["activity"] == "stirring"
    assert "gone" not in chain.active_names()
    assert chain.failures["broken"] == 1
    with pytest.raises(BackendError):
        FallbackChain([_Failing()]).describe([], "x", 10)


def test_keyframes_sharpness_and_selection():
    rng = np.random.default_rng(0)
    sharp = (rng.random((120, 160, 3)) * 255).astype(np.uint8)
    blurry = np.full((120, 160, 3), 128, np.uint8)
    assert sharpness(sharp) > sharpness(blurry)
    other_sharp = (np.random.default_rng(1).random((120, 160, 3)) * 255).astype(np.uint8)
    buf = KeyframeBuffer(maxlen=10)
    for i in range(10):
        buf.add(i, {2: sharp, 7: other_sharp}.get(i, blurry))
    assert [i for i, _ in buf.select(2)] == [2, 7]
    # an identical sharp frame is a near-duplicate and is not picked twice
    dup = KeyframeBuffer(maxlen=10)
    for i in range(10):
        dup.add(i, sharp if i in (2, 7) else blurry)
    assert [i for i, _ in dup.select(2)] == [2, 9]


def test_trigger_policy_cooldown_and_reasons(cfg):
    pol = TriggerPolicy(TriggerCfg(cooldown_s=3, refresh_interval_s=8, low_confidence=0.5))
    ctx = tea_ctx(cfg)
    ev = InteractionEvent("started", 0, ctx.interactions[0])
    ctx.interaction_events = [ev]
    ctx.timestamp = 1.0
    assert pol.check(ctx) == "interaction_started"
    ctx.timestamp = 2.0
    assert pol.check(ctx) is None  # cooldown
    ctx.interaction_events = []
    ctx.timestamp = 4.5
    ctx.activity = ActivityEvent("stirring", 0.9, 0, 10)
    assert pol.check(ctx) == "activity_change"
    ctx.timestamp = 13.0
    assert pol.check(ctx) == "refresh"
    every = TriggerPolicy(TriggerCfg(), every_n_frames=5)
    ctx.frame_idx = 10
    assert every.check(ctx) == "every_n_frames"


def test_engine_logs_and_never_boosts_with_mock(cfg, vocab, tmp_path):
    eng = VLMEngine(cfg, vocab, LABELS, lambda: (TEA_TASK, {"pour"}))
    eng.start(None, tmp_path)
    ctx = tea_ctx(cfg, activity="stirring", conf=0.7)
    ctx.interaction_events = [InteractionEvent("started", 100, ctx.interactions[0])]
    eng.process(ctx, np.zeros((480, 640, 3), np.uint8))
    out = eng.finalize()["vlm"]
    assert out["calls"] == 1 and out["backend_usage"] == {"mock": 1}
    assert ctx.semantic is not None and ctx.semantic.template == "task_step_check"
    assert ctx.activity.confidence == pytest.approx(0.7)  # mock never raises confidence
    rows = [json.loads(line) for line in (tmp_path / cfg.vlm.log_file).read_text().splitlines()]
    assert rows[0]["trigger"] == "interaction_started" and "prompt" in rows[0]


def test_engine_fuses_real_backend_and_confirms_kettle(cfg, vocab):
    class _Seeing(VLMBackend):
        name = "fake_real"

        def describe(self, images, prompt, max_tokens, system=""):
            return json.dumps(
                {
                    "activity": "pouring",
                    "objects": ["kettle", "cup"],
                    "confidence": 0.9,
                    "description": "Pouring water from a kettle.",
                }
            )

    eng = VLMEngine(cfg, vocab, LABELS, chain=FallbackChain([_Seeing()]))
    eng.start(None, None)
    ctx = tea_ctx(cfg, activity="pouring", conf=0.6, kettle_far=False)
    ctx.interactions = [Interaction(1, "right", 1, "kettle", "holding", 0.9, 80, hand_key="p1_right")]
    ctx.interaction_events = [InteractionEvent("started", 100, ctx.interactions[0])]
    eng.process(ctx, None)
    assert ctx.activity.confidence == pytest.approx(0.6 + cfg.vlm.fusion.agree_boost)
    assert ctx.activity.source.endswith("+vlm")
    assert ctx.objects[0].confirmed_label == "kettle"
