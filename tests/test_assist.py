from pathlib import Path

import pytest

from hbu.assist.feedback import Candidate, FeedbackManager, SafetyMonitor
from hbu.assist.strings import Strings, sentence
from hbu.assist.task_guidance import TaskRoutine, TaskStateMachine, list_routines
from hbu.assist.tts import SilentEngine, TTSChain, TTSEngine, TTSService
from hbu.config import AssistCfg, HandsCfg, load_yaml
from hbu.perception.hand_pose import make_hand_state
from hbu.perception.vocabulary import ObjectVocabulary
from hbu.schemas import (
    ActivityEvent,
    BBox,
    FrameContext,
    HandMotion,
    Interaction,
    MotionSummary,
    PersonState,
    Track,
)
from hbu.synthetic.hand_model import make_hand


@pytest.fixture
def strings(cfg):
    return Strings(cfg.path(cfg.assist.strings_dir))


@pytest.fixture
def tea(cfg, strings):
    routine = TaskRoutine.from_file(cfg.path(cfg.assist.tasks_dir) / "make_tea.yaml")
    return TaskStateMachine(routine, strings, fps=15, confirm_frames=3)


def scene(frame, activity=None, holding=None, spoon_box=None):
    hand = make_hand_state(0, "right", make_hand((420, 335), "open", 28, -20), HandsCfg())
    hand.person_id = 1
    objs = [
        Track(1, "kettle", BBox(75, 225, 145, 315), raw_label="bottle"),
        Track(2, "cup", BBox(298, 306, 342, 354)),
        Track(3, "spoon", spoon_box or BBox(445, 350, 495, 362)),
        Track(4, "container", BBox(498, 302, 552, 342), raw_label="bowl"),
        Track(5, "container", BBox(562, 310, 618, 346), raw_label="bowl"),
    ]
    ctx = FrameContext(
        frame, frame / 15, (640, 480), persons=[PersonState(1, BBox(230, 20, 470, 480), hands=[hand])], objects=objs
    )
    if holding is not None:
        ctx.interactions = [
            Interaction(1, "right", holding, objs[holding - 1].label, "holding", 0.9, 0, hand_key=hand.key)
        ]
    if activity:
        ctx.activity = ActivityEvent(
            activity,
            0.8,
            frame - 5 if activity != "pouring" else 0,
            frame,
            objects=[objs[holding - 1].label] if holding else [],
        )
    return ctx


def run(machine, events):
    """Feed frames, then one idle frame so the last activity segment ends (and completes)."""
    msgs = []
    for ctx in [*events, scene(events[-1].frame_idx + 1)]:
        msgs += machine.update(ctx)
    return msgs


def pour_frames(start):
    return [scene(start + i, "pouring", holding=1) for i in range(4)]


def transfer_frames(start, container_box):
    x1, y1, x2, y2 = container_box
    cx = (x1 + x2) / 2
    in_container = BBox(cx - 6, y1 - 20, cx + 6, y1 + 25)
    in_cup = BBox(314, 300, 326, 350)
    return [scene(start, holding=3, spoon_box=in_container), scene(start + 1, holding=3, spoon_box=in_cup)]


def stir_frames(start):
    return [scene(start + i, "stirring", holding=3, spoon_box=BBox(314, 300, 326, 350)) for i in range(4)]


def drink_frames(start):
    return [scene(start + i, "drinking", holding=2) for i in range(4)]


def statuses(machine):
    return {s.step_id: s.status for s in machine.status.steps}


def test_routines_load(cfg):
    routines = list_routines(cfg.path(cfg.assist.tasks_dir))
    assert {"make_tea", "brush_teeth", "take_medicine_reminder"} <= set(routines)
    tea = routines["make_tea"]
    assert [s.id for s in tea.steps] == ["pour", "add_tea", "add_sugar", "stir", "drink"]
    assert tea.steps[2].optional and tea.steps[4].terminal


def test_tea_in_order(tea):
    msgs = run(
        tea,
        pour_frames(0)
        + transfer_frames(10, (498, 302, 552, 342))
        + transfer_frames(20, (562, 310, 618, 346))
        + stir_frames(30)
        + drink_frames(40),
    )
    st = statuses(tea)
    assert all(v == "done" for v in st.values()), st
    assert tea.status.finished and not tea.status.issues
    texts = [m.text for m in msgs]
    assert texts[0].startswith("Let's make tea")
    assert any(t.startswith("Done: pouring water. Next: add tea to the cup.") for t in texts)
    # the "next" message locates an object for the next step that is not already in the hand
    nxt = next(t for t in texts if t.startswith("Done: pouring water"))
    assert "is on your" in nxt and "spoon" not in nxt.split("Next:")[1].split(".")[1]
    assert texts[-1] == "Your tea is ready. Enjoy!"


def test_activity_step_completes_when_the_activity_ends(tea):
    for ctx in pour_frames(0) + [scene(4 + i, "pouring", holding=1) for i in range(6)]:
        tea.update(ctx)
    assert statuses(tea)["pour"] == "current"  # still pouring: no "Done" yet
    msgs = tea.update(scene(20))  # pouring segment ended
    assert statuses(tea)["pour"] == "done"
    assert any(m.text.startswith("Done: pouring water") for m in msgs)


def test_tea_skipped_step(tea):
    msgs = run(
        tea,
        pour_frames(0)
        + transfer_frames(10, (498, 302, 552, 342))
        + transfer_frames(20, (562, 310, 618, 346))
        + drink_frames(40),
    )
    st = statuses(tea)
    assert st["stir"] == "missed" and st["drink"] == "done"
    assert [i["type"] for i in tea.status.issues] == ["missed"]
    assert any("skipped: stirring" in m.text and m.category == "correction" for m in msgs)


def test_tea_out_of_order(tea):
    msgs = run(
        tea,
        transfer_frames(0, (498, 302, 552, 342))
        + pour_frames(10)
        + transfer_frames(20, (562, 310, 618, 346))
        + stir_frames(30)
        + drink_frames(40),
    )
    st = statuses(tea)
    assert st["pour"] == "done_late" and st["add_tea"] == "done"
    kinds = [i["type"] for i in tea.status.issues]
    assert kinds == ["out_of_order", "done_late"]
    corr = [m for m in msgs if m.category == "correction"]
    assert corr and "before pouring water" in corr[0].text


def test_optional_step_not_reported(tea):
    run(tea, pour_frames(0) + transfer_frames(10, (498, 302, 552, 342)) + stir_frames(30) + drink_frames(40))
    st = statuses(tea)
    assert st["add_sugar"] == "skipped_optional" and not tea.status.issues


def test_vlm_keyword_picks_sugar_step(tea):
    tea.update(scene(0))
    for ctx in pour_frames(1):
        tea.update(ctx)
    for ctx in transfer_frames(10, (562, 310, 618, 346)):
        tea.update(ctx, vlm_words={"sugar"})
    st = statuses(tea)
    # the VLM said "sugar", so the transfer completes the sugar step; tea is now outstanding
    assert st["add_sugar"] == "done" and st["add_tea"] == "missed"
    assert tea.current_step().id == "add_tea"


def test_feedback_priority_cooldown_and_dedup():
    mgr = FeedbackManager(AssistCfg(cooldown_s=4, dedup_window_s=20, descriptive_interval_s=0, min_gap_s=1))
    ctx = FrameContext(0, 0.0, (640, 480))
    out = mgr.submit(
        [Candidate("You are pouring.", "descriptive", "a"), Candidate("Next: add tea.", "guidance", "g")], ctx
    )
    assert [f.text for f in out] == ["Next: add tea."]  # one non-safety message per frame, highest first
    ctx = FrameContext(15, 1.0, (640, 480))
    out = mgr.submit([Candidate("Careful! Hot kettle.", "safety", "s")], ctx)
    assert out and out[0].category == "safety"  # safety ignores the cooldown
    ctx = FrameContext(30, 2.0, (640, 480))
    assert mgr.submit([Candidate("Careful! Hot kettle.", "safety", "s")], ctx) == []  # safety cooldown
    ctx = FrameContext(90, 6.0, (640, 480))
    out = mgr.submit([Candidate("Next: add tea.", "guidance", "g")], ctx)
    assert out == [] and mgr.suppressed["duplicate"] >= 1  # no repeats
    assert mgr.suppressed["cooldown"] >= 1


def test_quiet_mode_and_brief_verbosity():
    mgr = FeedbackManager(AssistCfg(quiet_mode=True, verbosity="brief"))
    ctx = FrameContext(0, 0.0, (640, 480))
    out = mgr.submit(
        [
            Candidate("Done: pouring. Next: add tea.", "guidance", "g"),
            Candidate("Careful! The kettle is hot. Please move it slowly.", "safety", "s"),
        ],
        ctx,
    )
    assert [f.text for f in out] == ["Careful! The kettle is hot."]


def test_safety_hot_kettle_moving_fast(cfg, strings):
    vocab = ObjectVocabulary.from_file(cfg.path(cfg.vocabulary_file))
    mon = SafetyMonitor(load_yaml(cfg.path(cfg.assist.safety_rules_file)), vocab, strings, fps=15)
    ctx = scene(0, holding=1)
    ctx.objects[0].speed = 0.06  # 0.9 diagonals / s
    ctx.motion = MotionSummary(hands={"p1_right": HandMotion(speed=0.06)})
    out = mon.check(ctx, set())
    assert out and out[0].category == "safety" and "kettle is hot" in out[0].text
    ctx.objects[0].speed = 0.005
    ctx.motion = MotionSummary(hands={"p1_right": HandMotion(speed=0.005)})
    assert mon.check(ctx, set()) == []
    # the cup only counts as hot after the pour step
    cup_ctx = scene(1, holding=2)
    cup_ctx.objects[1].speed = 0.06
    assert mon.check(cup_ctx, set()) == []
    assert mon.check(cup_ctx, {"pour"})


def test_object_guidance_direction(tea):
    tea.update(scene(0))
    msgs = []
    ctx_list = pour_frames(1)
    for c in [*ctx_list, scene(5)]:  # pouring ends -> the pour step completes
        msgs += tea.update(c)
    nxt = [m for m in msgs if m.key == "next_after_pour"][0]
    # spoon (x~470) is to the image right of the hand (x~420); the camera faces the user,
    # so that is the user's left
    assert "The spoon is on your left" in nxt.text
    assert nxt.highlight == [3]


class _Broken(TTSEngine):
    name = "broken"

    def synthesize(self, text, path):
        raise RuntimeError("no audio device")


class _Fake(TTSEngine):
    name = "fake"

    def synthesize(self, text, path: Path):
        path.write_bytes(b"RIFF")
        return True


def test_tts_chain_fallback(tmp_path):
    chain = TTSChain([_Broken(), _Fake(), SilentEngine()])
    assert chain.synthesize("hi", tmp_path / "a").endswith("a.wav")
    assert TTSChain([_Broken(), SilentEngine()]).synthesize("hi", tmp_path / "b") is None
    got = []
    svc = TTSService(chain, asynchronous=True)
    svc.speak("hello", tmp_path / "c", got.append)
    svc.flush()
    svc.close()
    assert got and got[0].endswith("c.wav")


def test_sentence_capitalises_and_ends_with_punctuation():
    assert sentence("let's make tea. First: pour hot water") == "Let's make tea. First: pour hot water."
    assert sentence("your tea is ready. Enjoy!") == "Your tea is ready. Enjoy!"
    assert sentence("  done.  ") == "Done."
    assert sentence("") == ""


@pytest.fixture
def describer(cfg, strings):
    from hbu.assist.describer import Describer

    specs = load_yaml(cfg.path(cfg.activity.activities_file))["activities"]
    return Describer(specs, strings, "short", 0.5, 15, 5)


def test_unclear_activity_is_said_plainly(describer):
    ctx = scene(30)
    ctx.activity = ActivityEvent("unclear", 0.0, 0, 30, evidence=["hands not visible"])
    assert describer.describe(ctx).text == "The activity is unclear."


def test_descriptions_name_only_objects_the_detection_supports(describer):
    # the kettle is only a guessed name for a detected "bottle": not said until confirmed
    ctx = scene(30, "picking_up_object", holding=1)
    assert describer.describe(ctx).text == "You are picking something up."
    ctx.objects[0].confirmed_label = "kettle"
    assert describer.describe(ctx).text == "You are picking up the kettle."
    # a plainly detected cup is named
    assert describer.describe(scene(30, "drinking", holding=2)).text == "You are drinking from the cup."
    # stirring's spec object "tea" is never detected, and no cup in view: neutral wording
    ctx = scene(30, "stirring", holding=3)
    ctx.objects = [o for o in ctx.objects if o.label != "cup"]
    assert describer.describe(ctx).text == "You are stirring."


def test_unclear_is_described_but_never_prompted(cfg):
    """Hands leaving the view must not trigger a spoken or on-screen "unclear" prompt each time;
    it goes into the descriptions (and so into summaries) only."""
    from hbu.assist.stage import AssistFeedbackStage
    from hbu.perception.vocabulary import load_vocabulary

    c = cfg.updated({"assist": {"active_task": "", "modalities": {"audio": False}}})
    stage = AssistFeedbackStage(c, load_vocabulary(c))
    stage.start(None, None)
    prompts: list[str] = []
    for i, label in enumerate(["unclear", "picking_up_object", "unclear", "drinking", "unclear"]):
        frame = i * 15 * 30  # 30 s apart: no rate limit hides a prompt
        ctx = scene(frame, label if label != "unclear" else None, holding=2 if label != "unclear" else None)
        if label == "unclear":
            ctx.activity = ActivityEvent("unclear", 0.0, frame, frame, evidence=["hands not visible"])
        stage.process(ctx, None)
        prompts += [fb.text for fb in ctx.feedback]
    said = [d["text"] for d in stage.descriptions]
    assert said.count("The activity is unclear.") == 3
    assert not any("unclear" in p.lower() for p in prompts)
    assert "You are drinking from the cup." in prompts  # real activities are still prompted
