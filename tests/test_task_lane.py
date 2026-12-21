"""Live task assistant (one camera, two lanes) with SYNTHETIC perception and explicit timestamps:
the three routines advance, skipped / out-of-order / repeated steps are flagged, guidance is
spoken without repeats, frame-count settings are scaled to the lane rate, the fall alarm
always has priority, and the brush-teeth simulation."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from hbu.alerts import MockPlayer, MockSink
from hbu.factory import build_pipeline
from hbu.live.monitor import LiveMonitor
from hbu.live.task_lane import FALL_GATE_REASON, SharedPosePerception, lane_config, limit_threads
from hbu.pose.estimator import MockPoseEstimator
from hbu.safety.config import load_safety_config
from hbu.schemas import BBox, FrameContext, PersonState
from hbu.synthetic import BRUSH_VARIANTS, SCENARIOS, generate_scenario, sample_names, scenario_task, split_sample
from hbu.synthetic.renderer import render_frame
from hbu.synthetic.skeleton import scenario as skeleton


@pytest.fixture
def scfg(cfg, tmp_path):
    return load_safety_config(cfg.path(cfg.safety_file)).updated(
        {"alerts": {"dir": str(tmp_path / "alerts")}, "actions": {"mode": "rules"}}
    )


def monitor(cfg, scfg, **over):
    """The analysis switched on (it is off by default); tests run on made-up timestamps, so the
    real-time fall-rate gate is off unless a test turns it on."""
    s = scfg.updated({"tasks": {"gate_window_s": 0, "analysis": True}}).updated(over)
    return LiveMonitor(
        cfg, s, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()], speak=lambda _: None
    )


def run_routine(cfg, scfg, sample: str, lane_fps: float = 5.0):
    scen, variant = split_sample(sample)
    sc = generate_scenario(scen, variant)
    m = monitor(cfg, scfg, tasks={"fps": lane_fps, "routine_fps": {}})
    spoken: list[str] = []
    m.start_task(
        scenario_task(scen), pipeline_factory=lambda c: build_pipeline(c, scenario=sc, annotate=False), threaded=False
    )
    m.task_lane.say = spoken.append
    t = 0.0
    while t <= sc.frames[-1].timestamp:
        m.task_lane.step(None, t, (sc.width, sc.height))
        t += 1.0 / lane_fps
    st = m.task_status()
    m.close()
    return st, spoken


def steps(st):
    return {s["step_id"]: s["status"] for s in st["task"]["steps"]}


def issue_types(st):
    return {i["type"] for i in st["issues"]}


# ---------------------------------------------------------------------- continuous analysis (C1, Q12)
def run_analysis(cfg, scfg, sample: str = "tea_normal", lane_fps: float = 3.0):
    scen, variant = split_sample(sample)
    sc = generate_scenario(scen, variant)
    m = monitor(cfg, scfg, tasks={"analysis_fps": lane_fps})
    m.start_analysis(pipeline_factory=lambda c: build_pipeline(c, scenario=sc, annotate=False), threaded=False)
    seen: dict[str, set] = {"activity": set(), "objects": set(), "description": set(), "hand": set()}
    t = 0.0
    while t <= sc.frames[-1].timestamp:
        m.task_lane.step(None, t, (sc.width, sc.height))
        st = m.task_status()
        seen["activity"].add(st["activity"])
        seen["objects"].update(st["objects"])
        seen["description"].add(st["description"])
        seen["hand"].add(st["hand_object"])
        t += 1.0 / lane_fps
    return m, st, seen


def test_analysis_lane_describes_a_session_without_a_routine(cfg, scfg):
    m, st, seen = run_analysis(cfg, scfg)
    try:
        assert st["running"] and st["mode"] == "analysis" and st["title"] == "Live analysis"
        assert st["task"] is None and st["next_instruction"] is None  # no routine, no steps
        assert {"cup", "spoon"} <= seen["objects"] and "person" not in seen["objects"]
        assert seen["activity"] & {"pouring", "stirring", "drinking"}  # SYNTHETIC tea session
        assert any(d for d in seen["description"]) and any(h for h in seen["hand"])
        assert m.task_lane.fps == 3.0  # tasks.analysis_fps (frame skipping)
        labels = {o.label for o in m.behaviour.objects}  # the behaviour layer gets the lane's objects
        assert labels and "person" not in labels
    finally:
        m.close()


def test_analysis_lane_pauses_during_a_fall_check(cfg, scfg):
    m, _, _ = run_analysis(cfg, scfg, lane_fps=2.0)
    try:
        assert m.task_lane._gate()
        m.test_alarm(t=0.0)  # the buzzer sounds: fall priority
        assert not m.task_lane._gate() and m.task_status()["paused"]
        m.cancel("button", t=1.0)
        assert m.task_lane._gate()
    finally:
        m.close()


def test_analysis_starts_only_for_a_real_webcam_and_never_raises(cfg, scfg, monkeypatch):
    from hbu.live.camera import CameraSource, FakeCamera

    m = monitor(cfg, scfg)
    calls: list[bool] = []
    monkeypatch.setattr(m, "start_analysis", lambda **k: calls.append(k.get("for_camera")))
    m.start(FakeCamera([], live=True))  # tests and fakes: no models loaded
    m.stop()

    class Cap:
        def __init__(self, *a):
            pass

        def isOpened(self):  # noqa: N802
            return True

        def set(self, *a):
            return True

        def read(self):
            return True, np.zeros((48, 64, 3), np.uint8)

        def release(self):
            pass

    m.start(CameraSource(0, "dshow", warmup_frames=0, opener=lambda i, api: Cap(), windows=True))
    deadline = time.monotonic() + 3
    while not calls and time.monotonic() < deadline:
        time.sleep(0.02)
    m.stop()
    assert calls == [True]
    monkeypatch.undo()

    def broken(c):
        raise RuntimeError("no model")

    m.start_analysis(pipeline_factory=broken, threaded=False)  # logged, recorded, not raised
    assert any("live analysis could not start" in e["text"] for e in m.log)
    m.close()


def test_analysis_follows_the_monitor_and_returns_after_a_routine(cfg, scfg, monkeypatch):
    sc = generate_scenario("tea", "normal")
    factory = lambda c: build_pipeline(c, scenario=sc, annotate=False)  # noqa: E731
    m = monitor(cfg, scfg)
    m.start_analysis(pipeline_factory=factory, threaded=False)
    assert m.task_lane.analysing
    m.stop()
    assert not m.task_lane.running  # stopping the monitor stops the analysis
    m.start_task("make_tea", pipeline_factory=factory, threaded=False)
    m._analysis_source, m._threads = True, [object()]  # as while a webcam is monitored
    again: list[bool] = []
    monkeypatch.setattr(m, "start_analysis", lambda **k: again.append(k.get("for_camera")))
    m.stop_task()
    assert again == [True]
    m._threads = []
    m.close()


def test_stopping_while_the_analysis_is_still_starting(cfg, scfg):
    """A monitor stopped right after the start: the lane must stop cleanly (no join of an unstarted
    thread) and must not keep running afterwards."""
    import threading

    sc = generate_scenario("tea", "normal")

    def slow(c):
        time.sleep(0.5)  # models loading
        return build_pipeline(c, scenario=sc, annotate=False)

    m = monitor(cfg, scfg)
    m._analysis_source = True
    th = threading.Thread(target=lambda: m.start_analysis(pipeline_factory=slow, for_camera=True))
    th.start()
    time.sleep(0.1)
    m.stop()  # while the factory is still loading
    th.join(timeout=10)
    assert not th.is_alive() and not (m.task_lane and m.task_lane.running)
    time.sleep(0.3)
    assert not any(t.name == "task-lane" and t.is_alive() for t in threading.enumerate())  # no idle worker left
    m.close()


def test_analysis_is_off_by_default(cfg, scfg):
    """Off by default: on the test laptop it kept the fall monitor >= 4 fps in only 75 % of the samples."""
    assert not scfg.tasks.analysis
    m = LiveMonitor(cfg, scfg, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                    speak=lambda _: None)  # fmt: skip
    m.start_analysis(pipeline_factory=lambda c: build_pipeline(c, annotate=False), threaded=False)
    assert m.task_lane is None or not m.task_lane.running
    m.close()


def test_analysis_settings(scfg):
    t = scfg.tasks
    assert not t.routines_in_app and t.fps_for("") == t.analysis_fps and t.fps_for("make_tea") == t.fps


def test_fall_gate_pauses_below_4_and_resumes_only_at_5(cfg, scfg):
    """Hard gate: the analysis pauses while the fall lane's 10 s rate is below 4 fps and resumes at >= 5."""
    m, _, _ = run_analysis(cfg, scfg)
    lane = m.task_lane
    lane.tcfg = lane.tcfg.model_copy(update={"gate_window_s": 10.0})
    rate: dict[str, float | None] = {"v": None}
    windows: list[float] = []
    lane.fall_rate = lambda w: windows.append(w) or rate["v"]
    lane.gate_open = False
    try:
        assert not lane._gate()  # too little history: stays paused until the fall lane shows it is fast
        for v, open_ in ((6.0, True), (4.2, True), (3.9, False), (4.9, False), (5.0, True)):
            rate["v"] = v
            assert lane._gate() is open_, v
            st = m.task_status()
            assert st["paused"] is (not open_)
            assert st["pause_reason"] == ("" if open_ else FALL_GATE_REASON)
        assert set(windows) == {10.0}
    finally:
        m.close()


def test_monitor_fall_rate_is_measured_over_real_time(cfg, scfg):
    clock = {"t": 100.0}
    m = LiveMonitor(cfg, scfg, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                    speak=lambda _: None, clock=lambda: clock["t"])  # fmt: skip

    def run(fps: float, seconds: float) -> None:
        for _ in range(int(fps * seconds)):
            clock["t"] += 1.0 / fps
            m.process(None, 0.0, [])  # the monitor time stays put: the gate uses real (clock) time

    run(6, 5)
    assert m.fall_rate(10) is None  # less than 10 s of history
    run(6, 6)
    assert m.fall_rate(10) == pytest.approx(6, abs=0.15)
    run(2, 10)
    assert m.fall_rate(10) == pytest.approx(2, abs=0.15)
    clock["t"] += 10  # the fall lane stalled: no frames at all
    assert m.fall_rate(10) == 0
    m.close()


def test_threaded_analysis_never_runs_while_the_fall_lane_is_slow(cfg, scfg):
    m = monitor(cfg, scfg, tasks={"gate_window_s": 10, "analysis_threads": 0})
    sc = generate_scenario("tea", "normal")
    rate = {"v": 3.0}
    m.start_analysis(pipeline_factory=lambda c: build_pipeline(c, scenario=sc, annotate=False))
    lane = m.task_lane
    lane.fall_rate = lambda w: rate["v"]
    blank = np.zeros((sc.height, sc.width, 3), np.uint8)

    def feed(seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            lane.submit(blank, time.monotonic(), [])
            time.sleep(0.05)

    try:
        feed(1.0)
        assert lane.frame_idx == 0 and m.task_status()["pause_reason"] == FALL_GATE_REASON
        rate["v"] = 6.0
        feed(1.5)
        assert lane.frame_idx > 0 and not m.task_status()["paused"]
    finally:
        m.close()


def test_analysis_runs_lighter_than_a_routine(cfg, scfg):
    m = monitor(cfg, scfg)
    seen = {}

    def capture(c):
        seen["imgsz"], seen["stride"] = c.perception.imgsz, c.perception.detect_stride
        return build_pipeline(c, scenario=generate_scenario("tea", "normal"), annotate=False)

    lane = m._lane(capture)
    lane.build("")
    assert seen == {"imgsz": scfg.tasks.analysis_imgsz, "stride": scfg.tasks.analysis_detect_every}
    assert seen == {"imgsz": 320, "stride": 3}
    lane.build("make_tea")
    assert seen == {"imgsz": scfg.tasks.imgsz, "stride": scfg.tasks.detect_stride}
    m.close()


def test_thread_limit_applies_to_the_analysis_thread_only():
    torch = pytest.importorskip("torch")
    before = torch.get_num_threads()
    out: dict = {}
    th = threading.Thread(target=lambda: out.update(limit_threads(1)))
    th.start()
    th.join()
    assert out["detector"] == 1 and "not limited" in out["hands"]  # MediaPipe has no thread setting
    assert torch.get_num_threads() == before  # the fall lane's thread keeps its own threads
    assert limit_threads(0)["detector"] is None  # 0 = no limit


# ---------------------------------------------------------------------- routines on the live lane
@pytest.mark.parametrize("fps", [3.0, 5.0, 8.0])
def test_make_tea_completes_at_any_lane_rate(cfg, scfg, fps):
    st, spoken = run_routine(cfg, scfg, "tea_normal", fps)
    assert set(steps(st).values()) == {"done"} and st["finished"] and not st["issues"]
    assert spoken[0].startswith("Let's make tea") and "Enjoy" in spoken[-1]
    assert len(spoken) == len(set(spoken))  # no repeated sentences


def test_tea_skipped_and_out_of_order_flagged(cfg, scfg):
    st, spoken = run_routine(cfg, scfg, "tea_skip_step")
    assert steps(st)["stir"] == "missed" and any("skipped" in s for s in spoken)
    st, _ = run_routine(cfg, scfg, "tea_out_of_order")
    assert "out_of_order" in issue_types(st) and steps(st)["pour"] == "done_late"


def test_tea_rushed_gives_a_hot_kettle_safety_alert(cfg, scfg):
    st, spoken = run_routine(cfg, scfg, "tea_rushed")
    assert any(m["category"] == "safety" for m in st["messages"]) or any("careful" in s.lower() for s in spoken)


def test_take_medicine_and_double_dose(cfg, scfg):
    st, _ = run_routine(cfg, scfg, "medicine_normal")
    assert set(steps(st).values()) == {"done"}
    st, spoken = run_routine(cfg, scfg, "medicine_double_dose")
    assert "repeated" in issue_types(st) and any("second dose" in s for s in spoken)


def test_brush_teeth_routine(cfg, scfg):
    st, spoken = run_routine(cfg, scfg, "brush_normal")
    assert set(steps(st).values()) == {"done"} and not st["issues"] and spoken[0].startswith("Time to brush")
    st, spoken = run_routine(cfg, scfg, "brush_skip_brush")
    assert steps(st)["brush"] == "missed" and "Please brush your teeth" in spoken[-1]


def test_status_fields_for_the_dashboard(cfg, scfg):
    sc = generate_scenario("tea", "normal")
    m = monitor(cfg, scfg)
    m.start_task("make_tea", pipeline_factory=lambda c: build_pipeline(c, scenario=sc, annotate=False), threaded=False)
    for i in range(60):
        m.task_lane.step(None, i / 5.0, (sc.width, sc.height))
    st = m.status()["task"]
    assert st["running"] and st["title"] == "Make tea"
    assert st["next_instruction"].startswith("Next: ") and st["fps"] > 0 and st["frames"] == 60
    assert set(st["routines"]) == {"make_tea", "brush_teeth", "take_medicine_reminder"}
    assert m.stop_task()["running"] is False
    m.close()


# ---------------------------------------------------------------------- fall priority
def test_fall_has_priority_over_tasks(cfg, scfg):
    m = monitor(cfg, scfg)
    spoken: list[str] = []
    sc = generate_scenario("tea", "normal")
    m.start_task("make_tea", pipeline_factory=lambda c: build_pipeline(c, scenario=sc, annotate=False), threaded=False)
    m.task_lane.say = spoken.append
    assert m.fall_quiet() and m.task_lane._gate()
    for f in skeleton("fall_still", 10):  # a fall: the monitor enters an episode
        if f.t > 20:
            break
        m.process(None, f.t, [] if f.keypoints is None else [PersonState(1, f.bbox, pose=f.keypoints)])
    assert not m.fall_quiet()
    assert m.task_lane._gate() is False and m.task_lane.status()["paused"]
    m.task_lane.step(None, 0.0, (sc.width, sc.height))  # even if stepped, no task voice during a fall check
    assert spoken == []
    m.cancel("button")
    m.test_alarm()
    assert not m.fall_quiet()  # a test alarm also silences tasks
    m.close()


def _alarm_t(m, frames, pace_s: float = 0.0):
    for f in frames:
        time.sleep(pace_s)  # lets the threaded task lane (real-time rate) take some frames
        started = time.perf_counter()
        m.process(None, f.t, [] if f.keypoints is None else [PersonState(1, f.bbox, pose=f.keypoints)])
        assert time.perf_counter() - started < 0.5  # never held up by the task lane (1 s per step)
    return next((e["t"] for e in m.log if e.get("state") == "ALARM"), None)


def test_fall_alarm_is_unchanged_while_a_slow_routine_runs(cfg, scfg):
    """Fall detection keeps running on every frame while guidance runs (threaded, deliberately slow)."""
    s = scfg.updated({"actions": {"enabled": False}})
    frames = [f for f in skeleton("fall_still", 5) if f.t <= 40]
    m0 = monitor(cfg, s)
    baseline = _alarm_t(m0, frames)
    m0.close()
    sc = generate_scenario("tea", "normal")

    def slow_pipeline(c):
        pipe = build_pipeline(c, scenario=sc, annotate=False)
        inner = pipe.process_frame

        def process_frame(image, idx, t, size=None):
            time.sleep(1.0)  # a very busy task lane: blocking would show as 1 s per fall frame
            return inner(image, idx, t, (sc.width, sc.height))

        pipe.process_frame = process_frame
        return pipe

    m = monitor(cfg, s)
    m.start_task("make_tea", pipeline_factory=slow_pipeline, threaded=True)
    assert baseline is not None and _alarm_t(m, frames, pace_s=0.02) == baseline
    assert m.task_lane.frame_idx > 0  # guidance really ran alongside
    m.close()


def test_cpu_cap_stretches_the_lane_period(cfg, scfg):
    m = monitor(cfg, scfg, tasks={"max_cpu_share": 0.5})
    sc = generate_scenario("tea", "normal")
    m.start_task("make_tea", pipeline_factory=lambda c: build_pipeline(c, scenario=sc, annotate=False), threaded=False)
    lane = m.task_lane
    assert lane.min_gap() == pytest.approx(0.2)  # 5 frames/s until a processing time is known
    lane.proc_times.extend([0.3, 0.3])
    assert lane.min_gap() == pytest.approx(0.6)  # 0.3 s work at most half the time -> 1.7 frames/s
    lane.tcfg = lane.tcfg.model_copy(update={"max_cpu_share": 1.0})
    assert lane.min_gap() == pytest.approx(0.2)  # no cap
    m.close()


def test_routine_rate_cap(cfg, scfg):
    """Brushing and medicine run at 2 frames/s (less CPU), tea at the full 5 (stirring needs it)."""
    m = monitor(cfg, scfg)
    built: list = []
    for routine, fps in (("make_tea", 5.0), ("brush_teeth", 2.0), ("take_medicine_reminder", 2.0)):
        built.clear()
        m.start_task(routine, pipeline_factory=lambda c: built.append(c) or build_pipeline(c, annotate=False),
                     threaded=False)  # fmt: skip
        assert m.task_lane.fps == fps and built[0].video.fps_target == fps
        assert m.task_status()["nominal_fps"] == fps and m.task_lane.min_gap() == pytest.approx(1 / fps)
    m.close()


def test_lane_config_passes_the_detection_intervals(cfg):
    c = lane_config(cfg, "make_tea", 5.0, detect_interval_s=0.8, hands_interval_s=0.4)
    assert c.perception.detect_interval_s == 0.8 and c.hands.interval_s == 0.4
    assert cfg.perception.detect_interval_s == 0 and cfg.hands.interval_s == 0  # offline: frame strides


def test_synthetic_perception_follows_the_intervals(cfg):
    from hbu.perception.stage import SyntheticPerceptionStage
    from hbu.perception.vocabulary import load_vocabulary

    sc = generate_scenario("tea", "normal")
    seen = {}
    for name, over in (
        ("every", {}),
        ("spaced", {"perception": {"detect_interval_s": 0.8}, "hands": {"interval_s": 0.4}}),
    ):
        stage = SyntheticPerceptionStage(cfg.updated(over), load_vocabulary(cfg), sc)
        stage.start(None, None)
        det_frames = hand_frames = 0
        for i in range(25):  # 5 s at 5 frames/s
            before = (stage._last_det_t, stage._last_hand_t)
            stage.process(FrameContext(i, i / 5, (sc.width, sc.height)), None)
            det_frames += stage._last_det_t != before[0]
            hand_frames += stage._last_hand_t != before[1]
        seen[name] = (det_frames, hand_frames)
    assert seen["every"] == (25, 25) and seen["spaced"] == (7, 13)


def test_slow_fall_lane_makes_the_task_lane_back_off(cfg, scfg):
    m = monitor(cfg, scfg)
    sc = generate_scenario("tea", "normal")
    m.start_task("make_tea", pipeline_factory=lambda c: build_pipeline(c, scenario=sc, annotate=False), threaded=False)
    lane = m.task_lane
    lane.fall_fps = lambda: 2.0  # below min_fall_fps (4)
    for _ in range(5):
        lane._gate()
    assert lane.backoff > 1
    lane.fall_fps = lambda: 10.0
    for _ in range(10):
        lane._gate()
    assert lane.backoff == 1
    m.close()


def test_submit_keeps_only_the_newest_frame_and_never_blocks(cfg, scfg):
    m = monitor(cfg, scfg)
    sc = generate_scenario("tea", "normal")
    m.start_task("make_tea", pipeline_factory=lambda c: build_pipeline(c, scenario=sc, annotate=False), threaded=False)
    for i in range(50):
        m.task_lane.submit(None, i / 10, [])
    assert m.task_lane._latest[1] == pytest.approx(4.9)
    m.close()


# ---------------------------------------------------------------------- settings and sharing
def test_lane_config_scales_frame_counts_to_real_time(cfg):
    c = lane_config(cfg, "make_tea", 5.0)
    assert c.video.fps_target == 5.0 and c.assist.active_task == "make_tea"
    assert c.activity.window_size == round(cfg.activity.window_size / 3) and c.activity.stride >= 1
    assert c.motion.periodicity_min_lag >= 2 and c.motion.still_speed == pytest.approx(cfg.motion.still_speed * 3)
    assert c.pose.enabled is False and c.assist.modalities.audio is False


def test_shared_pose_is_attached_by_box_overlap():
    pose = np.ones((17, 3))
    posed = [PersonState(9, BBox(100, 100, 200, 400), pose=pose)]

    class Inner:
        def process(self, ctx, frame):
            ctx.persons = [PersonState(1, BBox(105, 95, 205, 410)), PersonState(2, BBox(400, 100, 500, 400))]

    stage = SharedPosePerception(Inner(), lambda: posed)
    ctx = FrameContext(0, 0.0, (640, 480))
    stage.process(ctx, None)
    assert ctx.persons[0].pose is pose and ctx.persons[1].pose is None


def test_task_api(cfg, scfg, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import hbu.app.api as api
    from hbu.app.api import create_app

    m = monitor(cfg, scfg)
    with TestClient(create_app(cfg, live=m, env_file=tmp_path / "none.env")) as c:  # Q3: hidden by default
        assert c.get("/task/routines").status_code == 404
        assert c.post("/task/start", params={"routine": "make_tea"}).status_code == 404
        assert c.get("/live/status").json()["task"]["running"] is False
    real = api.safety_config
    monkeypatch.setattr(api, "safety_config", lambda c: real(c).updated({"tasks": {"routines_in_app": True}}))
    with TestClient(create_app(cfg, live=m, env_file=tmp_path / "none.env")) as c:  # the dormant routes, on purpose
        routines = c.get("/task/routines").json()
        assert routines["brush_teeth"]["title"] == "Brush teeth" and routines["make_tea"]["steps"]
        assert c.post("/task/start", params={"routine": "nope"}).status_code == 400
        assert c.get("/task/status").json()["running"] is False
        assert c.get("/live/status").json()["task"]["running"] is False
    m.close()


# ---------------------------------------------------------------------- brush-teeth simulation
def test_brush_scenario_registered_and_rendered():
    assert "brush" in SCENARIOS and scenario_task("brush") == "brush_teeth"
    assert {f"brush_{v}" for v in BRUSH_VARIANTS} <= set(sample_names())
    sc = generate_scenario("brush", "normal")
    assert [s["step"] for s in sc.step_segments] == ["take_brush", "brush", "put_back"]
    assert "brushing_teeth" in {f.activity for f in sc.frames}
    img = render_frame(sc.frames[len(sc.frames) // 2], sc.width, sc.height)
    assert img.shape == (480, 640, 3)
    skip = generate_scenario("brush", "skip_brush")
    assert "brush" not in [s["step"] for s in skip.step_segments]


def test_activity_dataset_ignores_fall_clips(cfg, tmp_path):
    """Fall test clips (data/labeled/falls/) belong to the fall evaluation, not the activity classifier."""
    from hbu.activity.dataset import real_dataset
    from hbu.perception.vocabulary import load_vocabulary

    falls = tmp_path / "labeled" / "falls"
    falls.mkdir(parents=True)
    (falls / "lowering_stay.mp4").write_bytes(b"not a real video")
    (falls / "lowering_stay.json").write_text('{"fall_t": 6.5, "expect_alarm": true}', encoding="utf-8")
    ds = real_dataset(cfg, load_vocabulary(cfg), tmp_path / "labeled")
    assert len(ds) == 0  # skipped before any model is loaded or the file is opened
