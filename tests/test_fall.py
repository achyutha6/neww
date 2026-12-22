"""Fall monitor on SYNTHETIC skeleton scenarios with a fake clock (no real waiting).

Every scenario runs at 3 fps (a CPU webcam) and 15 fps: all timers are real-time seconds.
"""

import pytest

from hbu.safety import FallCfg, FallMonitor, FallState, load_fall_config
from hbu.safety.fall_monitor import CLUTCH, CRAWLING, FAILED_RISES, NO_MOVEMENT, NO_RESPONSE
from hbu.schemas import PersonState
from hbu.synthetic.skeleton import FALL_AT, SCENARIOS, scenario

FPS = (3, 15)
S = FallState


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def fall_cfg(cfg) -> FallCfg:
    return load_fall_config(cfg.path(cfg.safety_file))


def run(name, fps, cfg, cancel_on=None, person_id=1):
    """Feed a scenario through the monitor; ``cancel_on`` = state at which the user cancels (once)."""
    clock = FakeClock()
    mon = FallMonitor(cfg, clock=clock)
    for f in scenario(name, fps):
        clock.t = f.t
        people = [] if f.keypoints is None else [PersonState(person_id, f.bbox, pose=f.keypoints)]
        events = mon.update(people)  # timestamp from the (fake) clock
        if cancel_on is not None and any(e.state == cancel_on for e in events):
            mon.cancel()
            cancel_on = None
    return mon


def first(mon, state, reason=None):
    return next((e.t for e in mon.events if e.state == state and (reason is None or reason in e.reason)), None)


def states(mon):
    return {e.state for e in mon.events}


def indicators(mon):
    return {e.reason.split(": ", 1)[1] for e in mon.events if e.reason.startswith("possible injury indicator")}


# ---------------------------------------------------------------------- the timeline
@pytest.mark.parametrize("fps", FPS)
def test_full_timeline_check_in_pre_alarm_alarm(fall_cfg, fps):
    cfg = fall_cfg.updated({"indicators": {"response_s": 1000}})  # isolate the plain 10 / 30 / 60 s timeline
    mon = run("fall_moving", fps, cfg)
    fall = first(mon, S.POSSIBLE_FALL)
    assert FALL_AT <= fall <= FALL_AT + 0.8
    assert first(mon, S.CONFIRMED_DOWN) == pytest.approx(fall + 2, abs=1 / fps + 1e-6)
    tol = 1 / fps + 1e-6
    assert first(mon, S.CHECK_IN) == pytest.approx(fall + 10, abs=tol)
    assert first(mon, S.PRE_ALARM) == pytest.approx(fall + 30, abs=tol)
    assert first(mon, S.ALARM) == pytest.approx(fall + 60, abs=tol)
    assert not indicators(mon) and mon.alarm


@pytest.mark.parametrize("fps", FPS)
def test_no_response_to_the_check_in_shortens_the_countdown(fall_cfg, fps):
    cfg = fall_cfg.updated({"indicators": {"respond_speed": 10.0}})  # the small wiggle is not a response here
    mon = run("fall_moving", fps, cfg)
    fall, check_in = first(mon, S.POSSIBLE_FALL), first(mon, S.CHECK_IN)
    assert NO_RESPONSE in indicators(mon)
    assert first(mon, S.PRE_ALARM) == pytest.approx(check_in + 15, abs=1 / fps + 1e-6)
    assert first(mon, S.ALARM) == pytest.approx(fall + 30, abs=1 / fps + 1e-6)  # 60 s x urgent factor 0.5


def test_moving_after_check_in_is_a_response(fall_cfg):
    mon = run("fall_moving", 10, fall_cfg)
    assert NO_RESPONSE not in indicators(mon)
    assert first(mon, S.ALARM) == pytest.approx(first(mon, S.POSSIBLE_FALL) + 60, abs=0.2)  # the configured timer


def test_same_alarm_time_at_3_and_15_fps(fall_cfg):
    alarms = [first(run("fall_moving", fps, fall_cfg), S.ALARM) for fps in FPS]
    assert abs(alarms[0] - alarms[1]) <= 1.0


# ---------------------------------------------------------------------- possible injury indicators
@pytest.mark.parametrize("fps", FPS)
@pytest.mark.parametrize(
    "name, indicator",
    [
        ("fall_still", NO_MOVEMENT),
        ("fall_failed_rises", FAILED_RISES),
        ("fall_clutch_hip", CLUTCH.format(part="hip")),
        ("fall_crawl", CRAWLING),
    ],
)
def test_injury_indicators_shorten_the_countdown(fall_cfg, fps, name, indicator):
    mon = run(name, fps, fall_cfg)
    assert indicator in indicators(mon)
    fall = first(mon, S.POSSIBLE_FALL)
    assert first(mon, S.ALARM) <= fall + 30 + 1 / fps + 1e-6
    assert S.RECOVERED not in states(mon)


@pytest.mark.parametrize("fps", FPS)
def test_brief_attempts_to_get_up_do_not_reset_the_timer(fall_cfg, fps):
    mon = run("fall_failed_rises", fps, fall_cfg)
    assert mon.trackers[1].failed_rises >= 2
    fall = first(mon, S.POSSIBLE_FALL)
    assert first(mon, S.CHECK_IN) <= fall + 10 + 1 / fps + 1e-6  # measured from the fall, not from the last rise


def test_wording_never_claims_a_diagnosis(fall_cfg):
    for name in SCENARIOS:
        for e in run(name, 3, fall_cfg).events:
            text = e.reason.lower()
            assert "diagnos" not in text and "fracture" not in text and "broken" not in text
            assert "injur" not in text or "possible injury indicator" in text


# ---------------------------------------------------------------------- recovery, cancel, leaving
@pytest.mark.parametrize("fps", FPS)
def test_recovery_before_the_check_in(fall_cfg, fps):
    mon = run("fall_recover", fps, fall_cfg)
    assert first(mon, S.RECOVERED) is not None
    assert not states(mon) & {S.CHECK_IN, S.PRE_ALARM, S.ALARM}
    tr = mon.trackers[1]
    assert tr.state == S.RECOVERED and not tr.in_episode


@pytest.mark.parametrize("fps", FPS)
def test_recovery_after_the_check_in(fall_cfg, fps):
    mon = run("fall_recover_late", fps, fall_cfg)
    assert first(mon, S.CHECK_IN) < first(mon, S.RECOVERED)
    assert not states(mon) & {S.PRE_ALARM, S.ALARM}


@pytest.mark.parametrize("fps", FPS)
def test_cancel_by_user_stops_the_countdown(fall_cfg, fps):
    mon = run("fall_moving", fps, fall_cfg, cancel_on=S.CHECK_IN)
    assert first(mon, S.CHECK_IN) <= first(mon, S.CANCELLED_BY_USER)
    assert S.ALARM not in states(mon) and not mon.alarm
    assert mon.trackers[1].state == S.CANCELLED_BY_USER


def test_still_on_the_floor_long_after_a_cancel_checks_in_again(fall_cfg):
    cfg = fall_cfg.updated({"rearm_after_cancel_s": 20})
    mon = run("fall_moving", 3, cfg, cancel_on=S.CHECK_IN)
    cancelled = first(mon, S.CANCELLED_BY_USER)
    rearmed = first(mon, S.CONFIRMED_DOWN, "after the cancel")
    assert rearmed == pytest.approx(cancelled + 20, abs=0.4)
    assert (
        first(mon, S.CHECK_IN, "check in") is not None
        and max(e.t for e in mon.events if e.state == S.CHECK_IN) > rearmed
    )


@pytest.mark.parametrize("fps", FPS)
def test_person_lost_after_a_fall_still_raises_the_alarm(fall_cfg, fps):
    mon = run("fall_leave", fps, fall_cfg)
    lost = first(mon, S.PERSON_LOST)
    assert lost is not None and first(mon, S.ALARM) > lost
    assert "not visible" in next(e.reason for e in mon.events if e.state == S.ALARM)
    assert mon.status()[0]["visible"] is False


def test_a_person_who_reappears_after_a_fall_keeps_the_episode(fall_cfg):
    clock = FakeClock()
    mon = FallMonitor(fall_cfg, clock=clock)
    frames = scenario("fall_recover", 3)
    split = next(i for i, f in enumerate(frames) if f.t > FALL_AT + 3)
    for f in frames[:split]:
        clock.t = f.t
        mon.update([PersonState(1, f.bbox, pose=f.keypoints)])
    for _ in range(9):  # 3 s out of view
        clock.t += 1 / 3
        mon.update([])
    assert first(mon, S.PERSON_LOST) is not None
    for f in frames[split:]:
        clock.t += 1 / 3
        mon.update([PersonState(2, f.bbox, pose=f.keypoints)])  # new track id after re-detection
    assert 1 not in mon.trackers and mon.trackers[2].state == S.RECOVERED


# ---------------------------------------------------------------------- hard negatives
HARD_NEGATIVES = [
    "stumble", "sit_chair", "sit_quick", "lie_down", "bend_pick_up", "kneel", "leave_upright", "wave", "walk",
    "reach",
]  # fmt: skip


@pytest.mark.parametrize("fps", FPS)
@pytest.mark.parametrize("name", HARD_NEGATIVES)
def test_hard_negatives_never_alarm(fall_cfg, fps, name):
    mon = run(name, fps, fall_cfg)
    assert states(mon) <= {S.POSSIBLE_FALL, S.MONITORING}, [e.to_dict() for e in mon.events]
    if S.POSSIBLE_FALL in states(mon):  # only a stumble may look like a fall for a moment
        assert name == "stumble" and mon.events[-1].state == S.MONITORING
    assert not mon.alarm


def test_leaving_upright_is_forgotten(fall_cfg):
    mon = run("leave_upright", 3, fall_cfg)
    assert mon.trackers == {} and mon.events == []


def test_every_scenario_is_tested():
    assert set(SCENARIOS) == {
        "fall_still", "fall_moving", "fall_recover", "fall_recover_late", "fall_failed_rises", "fall_clutch_hip",
        "fall_crawl", "fall_leave", "fall_recover_40", "fall_wave_cancel", "fall_clutch_chest", *HARD_NEGATIVES,
    }  # fmt: skip


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError):
        FallCfg.model_validate({"timeline": {"alarm_seconds": 60}})
