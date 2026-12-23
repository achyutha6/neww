"""Fall-monitor settings from ``configs/safety.yaml`` (validated; unknown keys are errors)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from hbu.config import Config, load_yaml


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PostureCfg(_S):
    upright_max_torso_deg: float = 30.0
    upright_max_drop: float = 0.15
    down_min_torso_deg: float = 55.0
    down_min_drop: float = 0.35


class DetectCfg(_S):
    window_s: float = 1.5
    min_drop: float = 0.30
    min_speed: float = 0.6


class TimelineCfg(_S):
    check_in_s: float = 10.0
    pre_alarm_s: float = 30.0
    alarm_s: float = 60.0


class IndicatorCfg(_S):
    still_speed: float = 0.08
    no_movement_s: float = 8.0
    failed_rises: int = 2
    clutch_radius: float = 0.12
    clutch_s: float = 3.0
    crawl_speed: float = 0.10
    crawl_s: float = 2.0
    response_s: float = 15.0
    respond_speed: float = 0.15


class FallCfg(_S):
    enabled: bool = True
    min_keypoint_conf: float = 0.3
    posture: PostureCfg = Field(default_factory=PostureCfg)
    detect: DetectCfg = Field(default_factory=DetectCfg)
    confirm_s: float = 2.0
    recover_s: float = 3.0
    lost_s: float = 2.0
    timeline: TimelineCfg = Field(default_factory=TimelineCfg)
    urgent_factor: float = 0.5
    rearm_after_cancel_s: float = 120.0
    indicators: IndicatorCfg = Field(default_factory=IndicatorCfg)

    def updated(self, overrides: dict) -> FallCfg:
        from hbu.config import _deep_merge

        return FallCfg.model_validate(_deep_merge(self.model_dump(), overrides))


class LiveCfg(_S):
    camera_index: int = 0
    camera_backend: str = "dshow"  # tried first; Windows then tries dshow, msmf, any
    camera_warmup_frames: int = 5  # discarded after opening (exposure settling)
    frame_width: int = 640
    frame_height: int = 480
    pose_imgsz: int = 416
    keypoint_smoothing: float = 0.5  # Step 11: weight of the new frame for the drawn skeleton and body actions
    # (1 = off); the fall logic always uses the raw key points
    max_process_fps: float = 10.0
    reconnect_min_s: float = 1.0
    reconnect_max_s: float = 10.0
    stale_frame_s: float = 3.0
    dark_mean: float = 35.0
    blocked_std: float = 8.0
    quality_every_s: float = 1.0
    jpeg_quality: int = 70
    stream_fps: float = 8.0
    frozen_tick_s: float = 0.25
    cancel_key: str = "c"
    arms_up_s: float = 2.0
    arms_up_margin: float = 0.15


class AlarmMessages(_S):
    check_in: str = "Are you OK? If you are OK, raise both arms or press I am OK."
    pre_alarm: str = "I will sound the alarm in {seconds} seconds. Raise both arms or press I am OK to cancel."
    alarm: str = "Alarm. Someone needs to help now. If you are fine, raise both arms or press I am OK."
    recovered: str = "Good, you are up again."
    cancelled: str = "OK. I have cancelled the alarm."


class AlarmCfg(_S):
    speak: bool = True
    server_sound: bool = True
    buzzer_from: Literal["possible_fall", "alarm"] = "possible_fall"  # Q2: from the first fall detection
    siren_max_s: float = 0.0  # 0 = until "I AM OK" (Q2); > 0 = stop the buzzer after this (alarm stays)
    test_alarm_s: float = 0.0  # 0 = the test buzzer sounds until "I AM OK"
    snapshot: bool = True
    messages: AlarmMessages = Field(default_factory=AlarmMessages)


class AlertsCfg(_S):
    person_name: str = "the person"
    camera_name: str = "Living room"
    reminder_min: float = 10.0  # "still down" entry in the alert log every N minutes while the alarm lasts
    dir: str = "outputs/alerts"
    # email was removed; these keys are still accepted (and ignored) so older settings files load
    email: bool = False
    retry_base_s: float = 5.0
    retry_max_s: float = 300.0
    timeout_s: float = 20.0


class ActionsCfg(_S):
    enabled: bool = True
    model: str = "models/body_action_clf.joblib"
    mode: str = "hybrid"  # rules | classifier | hybrid
    rule_weight: float = 0.5
    smooth_s: float = 0.6


class TasksCfg(_S):
    """Live analysis lane on the monitor's frames: continuous analysis without a routine (C1, Q12),
    or a routine (Make tea, Brush teeth, Take medicine; dormant in the app, Q3)."""

    enabled: bool = True
    analysis: bool = False  # continuous live analysis (no routine) on a real webcam; off: on this PC it
    # pushed the fall monitor below 4 fps in more than 10 % of the samples (docs/PROGRESS.md, Step 7b)
    analysis_fps: float = 3.0  # frame skipping: the analysis lane processes at most this many frames/s
    analysis_imgsz: int = 320  # object-detector input size in the analysis (lighter than routines' imgsz)
    analysis_detect_every: int = 3  # object detection on every n-th analysis frame (tracked in between)
    analysis_threads: int = 2  # CPU threads the analysis detector may use (the fall lane keeps the others)
    gate_window_s: float = 10.0  # hard gate: fall-lane rate measured over this many seconds (real time; 0 = off)
    resume_fall_fps: float = 5.0  # the paused analysis resumes once the fall lane is at least this fast
    routines_in_app: bool = False  # Q3: routines (and the /task/* routes) are hidden in the app
    fps: float = 5.0  # nominal task-lane rate; the activity windows are scaled to it (stirring needs >= 5)
    routine_fps: dict[str, float] = Field(  # per-routine rate cap (overrides fps): less CPU for slow routines
        default_factory=lambda: {"brush_teeth": 2.0, "take_medicine_reminder": 2.0}
    )
    detect_stride: int = 1  # used only when detect_interval_s is 0: detection every n-th lane frame
    detect_interval_s: float = 0.0  # > 0: object detection at most this often (real time), tracked between
    hands_interval_s: float = 0.0  # hand landmarks at most this often (0 = every lane frame)
    max_cpu_share: float = 1.0  # cap: the lane is busy at most this share of the time (1.0 = no cap)

    def fps_for(self, routine: str | None) -> float:
        if not routine:
            return float(self.analysis_fps)  # the analysis lane (no routine)
        return float(self.routine_fps.get(routine, self.fps))

    imgsz: int = 416  # object-detector input size in the live lane (smaller = faster on a CPU)
    vlm_backends: list[str] = Field(default_factory=lambda: ["mock"])  # offline unless changed on purpose
    min_fall_fps: float = 4.0  # below this fall-lane rate (over gate_window_s) the analysis pauses completely
    speak: bool = True
    max_messages: int = 20


class BehaviourCfg(_S):
    """Behaviour layer: context activities, sitting / screen / phone time, inactivity, records."""

    enabled: bool = True
    scan_interval_s: float = 3.0  # object scan at most this often (real time)
    scan_all_classes: bool = False  # addition A: every class but detector.exclude and person (else scan_classes)
    show_boxes: bool = True  # labelled boxes of the scanned objects on the live view
    scene_scan: bool = False  # slow scan of the room with the larger detector (books, shelves, chairs, bags)
    scene_scan_interval_s: float = 10.0  # furniture and shelves rarely move
    scene_scan_imgsz: int = 640
    scene_scan_conf: float = 0.2
    open_vocab_scan: bool = True  # extra objects COCO lacks (a pen, keys, a pan): detector.open_vocab.live_model
    open_vocab_interval_s: float = 4.0  # slower than the COCO scan (heavier on a CPU)
    open_vocab_imgsz: int = 416  # larger than the COCO scan: small things such as a pen or a phone
    open_vocab_conf: float = 0.3
    confirm_scans: int = 2  # an object is "visible" once seen in this many of the last confirm_window scans
    confirm_window: int = 3  # (else "possibly"; validation 2026-12-23: false labels -31 %)
    around_distance: float = 1.5  # objects "around the person": within this many person heights of the body
    scan_imgsz: int = 320
    scan_conf: float = 0.35
    scan_classes: list[str] = Field(default_factory=lambda: ["cell phone", "laptop", "keyboard", "mouse", "book"])
    object_memory_s: float = 8.0  # a seen object counts this long (the scan is slow)
    near_hand: float = 0.25  # object within this many body heights of a wrist (or the face, phone)
    sit_break_min: float = 45.0  # 0 = off
    work_break_min: float = 50.0
    phone_break_min: float = 30.0
    repeat_min: float = 20.0  # same reminder again after this if nothing changed
    break_reset_s: float = 60.0  # standing / away this long ends a sitting stretch
    context_gap_s: float = 120.0  # looking away this long ends a computer / phone stretch
    still_speed: float = 0.08  # fastest keypoint below this (body heights / s) = not moving
    motion_window_s: float = 2.0
    inactivity_min: float = 30.0  # visible and not moving this long -> spoken check (0 = off)
    inactivity_response_s: float = 120.0  # still no movement after the check -> note on the dashboard
    inactivity_at_night: bool = False
    quiet_hours: list[str] = Field(default_factory=lambda: ["22:00", "07:00"])  # no reminders (sleep)
    speak: bool = True
    records_dir: str = "outputs/records"  # one JSON per day: labels and durations, never images
    save_every_s: float = 60.0
    max_gap_s: float = 5.0  # longer gaps between frames are not counted as time in an activity
    baseline_days: int = 7  # "less active than usual": compared with up to this many previous days
    min_baseline_days: int = 3
    min_monitored_h: float = 2.0  # today must have been monitored this long first
    low_activity_ratio: float = 0.5  # active share below half the usual -> note
    compare_from_hour: int = 12


class RecordsCfg(_S):
    """Records kept on this PC (hbu/records.py): labels and text only, never video or images."""

    keep_days: int = 30  # older analyses, live event logs and daily activity files are deleted (0 = keep)
    save_analyses: bool = True  # each finished video analysis -> <output.dir>/records/analyses/
    save_live_events: bool = True  # live camera event log -> events_YYYY-MM-DD.jsonl in behaviour.records_dir


class FinderCfg(_S):
    """Searching, object finding and spoken locations (addition B, N3, N4)."""

    enabled: bool = True
    objects: dict[str, list[str]] = Field(  # searchable name -> detector labels (N4: keys, wallet, phone)
        default_factory=lambda: {"keys": ["keys", "key"], "wallet": ["wallet", "purse"],
                                 "phone": ["cell phone", "mobile phone", "phone", "iphone", "smartphone"]}  # fmt: skip
    )
    recent_s: float = 300.0  # a location older than this is not spoken ("I can't find ...")
    announce: bool = True  # say the known locations when searching is recognised
    announce_cooldown_s: float = 120.0
    search_window_s: float = 20.0  # PROPOSED searching definition (to be approved, Q5)
    min_reaches: int = 2  # reaching or bending episodes
    min_walk_s: float = 3.0  # walking between places
    min_head_turns: int = 2  # looking around
    head_turn: float = 0.25  # nose offset from the shoulder midpoint (shoulder widths) that counts as a turn


# Speed profiles (requirement 12, Q10). A profile fills in these settings unless they are set explicitly
# in configs/safety.yaml or configs/safety.local.yaml (explicit values always win). "low" is tuned for
# the i5-8350U test laptop (4 cores, no GPU); "balanced" and "high" use larger models (downloaded on
# first use) and need a faster CPU or a GPU. The fall lane must stay >= tasks.min_fall_fps.
PROFILES: dict[str, dict[str, object]] = {
    "low": {
        "performance.pose_model": "yolov8n-pose.pt",
        "performance.detector_model": "yolov8n.pt",
        "live.pose_imgsz": 416,
        "behaviour.scan_imgsz": 320,
        "behaviour.scan_interval_s": 3.0,
        "tasks.analysis_imgsz": 320,
        "tasks.analysis_fps": 3.0,
    },
    "balanced": {
        "performance.pose_model": "yolov8n-pose.pt",
        "performance.detector_model": "yolov8s.pt",
        "live.pose_imgsz": 480,
        "behaviour.scan_imgsz": 416,
        "behaviour.scan_interval_s": 2.0,
        "tasks.analysis_imgsz": 416,
        "tasks.analysis_fps": 3.0,
    },
    "high": {
        "performance.pose_model": "yolov8s-pose.pt",
        "performance.detector_model": "yolov8m.pt",
        "live.pose_imgsz": 640,
        "behaviour.scan_imgsz": 640,
        "behaviour.scan_interval_s": 1.0,
        "tasks.analysis_imgsz": 640,
        "tasks.analysis_fps": 5.0,
    },
}


class PerformanceCfg(_S):
    """Speed profile; the model names come from it unless set here explicitly."""

    profile: Literal["low", "balanced", "high"] = "low"
    pose_model: str = "yolov8n-pose.pt"  # fall lane (and the skeleton)
    detector_model: str = "yolov8n.pt"  # live object scan and analysis


def apply_profile(data: dict) -> dict:
    """Fill the profile's settings into ``data`` where they are not set explicitly."""
    perf = data.setdefault("performance", {}) or {}
    data["performance"] = perf
    name = perf.get("profile", "low")
    if name not in PROFILES:
        raise ValueError(f"performance.profile must be one of {sorted(PROFILES)}, not {name!r}")
    for path, value in PROFILES[name].items():
        section, key = path.split(".")
        sec = data.get(section) or {}
        data[section] = sec
        sec.setdefault(key, value)
    return data


class SafetyCfg(_S):
    fall: FallCfg = Field(default_factory=FallCfg)
    actions: ActionsCfg = Field(default_factory=ActionsCfg)
    tasks: TasksCfg = Field(default_factory=TasksCfg)
    behaviour: BehaviourCfg = Field(default_factory=BehaviourCfg)
    live: LiveCfg = Field(default_factory=LiveCfg)
    alarm: AlarmCfg = Field(default_factory=AlarmCfg)
    alerts: AlertsCfg = Field(default_factory=AlertsCfg)
    records: RecordsCfg = Field(default_factory=RecordsCfg)
    performance: PerformanceCfg = Field(default_factory=PerformanceCfg)
    finder: FinderCfg = Field(default_factory=FinderCfg)

    def updated(self, overrides: dict) -> SafetyCfg:
        from hbu.config import _deep_merge

        return SafetyCfg.model_validate(_deep_merge(self.model_dump(), overrides))


def load_fall_config(path: str | Path) -> FallCfg:
    return FallCfg.model_validate((load_yaml(path) or {}).get("fall", {}))


def fall_config(cfg: Config) -> FallCfg:
    return load_fall_config(cfg.path(cfg.safety_file))


def local_settings_path(path: str | Path) -> Path:
    """``configs/safety.local.yaml``: the user's own settings (setup wizard, system check).
    The installer never overwrites it, so updates keep them."""
    p = Path(path)
    return p.with_name(p.stem + ".local" + p.suffix)


def load_safety_config(path: str | Path, profile: str | None = None) -> SafetyCfg:
    """``profile`` replaces ``performance.profile`` (e.g. for the benchmark)."""
    from hbu.config import _deep_merge

    data = load_yaml(path) or {}
    local = local_settings_path(path)
    if local.is_file():
        data = _deep_merge(data, load_yaml(local) or {})
    if profile:
        data = _deep_merge(data, {"performance": {"profile": profile}})
    return SafetyCfg.model_validate(apply_profile(data))


def safety_config(cfg: Config) -> SafetyCfg:
    return load_safety_config(cfg.path(cfg.safety_file))
