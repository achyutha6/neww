"""Live fall monitor: camera -> pose -> fall state machine -> local alarm and alert log.

Two threads: the capture thread keeps the newest frame; the processing thread estimates
poses, updates the :class:`~hbu.safety.FallMonitor` with the frame's timestamp, drives the
alarm (speech, banner, siren) and the alert log (JSONL; HBU sends no email), and
keeps the annotated frame for the MJPEG stream. No video is recorded: only one
annotated snapshot is saved at ALARM, and for a live camera the text event log is kept
per day in the records folder (hbu/records.py).

``process``/``idle``/``cancel`` take explicit timestamps, so tests drive the monitor
with a fake clock and no threads. ``time_scale`` > 1 (video files only) accelerates the
clock for testing; it is logged and shown everywhere.

An assistive aid, not a medical device: it can miss falls or raise false alarms, needs
the whole body in view, and needs the consent of anyone filmed.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from hbu.alerts.base import AlertSink, JsonlSink
from hbu.alerts.incidents import AlertManager
from hbu.alerts.siren import SoundPlayer, default_player, write_siren
from hbu.config import Config
from hbu.live.alarm import AlarmController
from hbu.live.behaviour import BehaviourMonitor, ObjectScanner, SeenObject
from hbu.live.camera import (
    CameraSource,
    CaptureThread,
    FrameSource,
    LatestFrame,
    SkeletonSource,
    VideoFileSource,
    frame_quality,
)
from hbu.live.draw import draw_live
from hbu.pose.actions import ActionSettings, BodyActionClassifier, BodyActionRecognizer
from hbu.pose.estimator import PoseEstimator
from hbu.pose.keypoints import KeypointSmoother, missing_parts, visibility_text
from hbu.records import Records
from hbu.safety.config import SafetyCfg, safety_config
from hbu.safety.fall_monitor import FallEvent, FallMonitor, FallState
from hbu.safety.gestures import HoldDetector, arms_raised
from hbu.schemas import PersonState

log = logging.getLogger(__name__)
S = FallState

DISCLAIMER = (
    "Assistive aid, not a medical device: it can miss falls or raise false alarms, needs the "
    "whole body in view, and needs the consent of anyone filmed."
)
SEVERITY = [
    S.ALARM,
    S.PRE_ALARM,
    S.CHECK_IN,
    S.PERSON_LOST,
    S.CONFIRMED_DOWN,
    S.POSSIBLE_FALL,
    S.CANCELLED_BY_USER,
    S.RECOVERED,
    S.MONITORING,
]
NEXT_STEP = {0: "check-in", 1: "pre-alarm", 2: "alarm"}


def make_source(source: int | str, scfg: SafetyCfg) -> FrameSource:
    """``0``/``"0"`` = webcam index, ``synthetic:<scenario>`` = SYNTHETIC skeleton, else a file."""
    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        lv = scfg.live
        return CameraSource(int(source), lv.camera_backend, lv.frame_width, lv.frame_height, lv.camera_warmup_frames)
    if source.startswith("synthetic:"):
        return SkeletonSource(source.split(":", 1)[1], fps=10.0)
    if source.lower().endswith(".json"):  # a SYNTHETIC sample (data/samples/falls/*.json)
        if not Path(source).is_file():
            raise FileNotFoundError(f"No such sample file: {source}")
        return SkeletonSource(source)
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"No such video file: {path}")
    return VideoFileSource(path)


BODY_PHRASES = {  # body action -> a plain description (only detected actions; "unclear" says nothing)
    "standing": "You are standing.",
    "sitting": "You are sitting.",
    "walking": "You are walking.",
    "lying_down": "You are lying down.",
    "bending": "You are bending down.",
    "waving": "You are waving.",
    "reaching": "You are reaching for something.",
}


class LiveMonitor:
    def __init__(
        self,
        cfg: Config,
        scfg: SafetyCfg | None = None,
        estimator: PoseEstimator | None = None,
        player: SoundPlayer | None = None,
        sinks: list[AlertSink] | None = None,
        speak: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        env_file: str | Path | None = None,
    ) -> None:
        self.scfg = scfg or safety_config(cfg)
        perf = self.scfg.performance  # speed profile: model sizes for the fall lane and the object scan
        self.cfg = cfg.updated({"pose": {"model": perf.pose_model}, "detector": {"model": perf.detector_model}})
        self._scfg_from_file = scfg is None
        self.clock, self.wall = clock, wall
        self.alerts_dir = cfg.path(self.scfg.alerts.dir)
        self.env_file = Path(env_file) if env_file else cfg.path(".env")
        self._estimator = estimator
        self.player = player or default_player(self.scfg.alarm.server_sound)
        self._custom_sinks = sinks
        self._speak_fn = speak
        self.time_scale = 1.0
        self.wanted = False  # started and not stopped on purpose: the launcher's watchdog keeps it running
        self.source_spec: str | None = None
        self.source_name = ""
        self._lock = threading.RLock()
        self._threads: list[threading.Thread] = []
        self._capture: CaptureThread | None = None
        self._stop = threading.Event()
        self._tts = None
        self._task_tts = None
        self.task_lane = None  # created on the first start_task() / start_analysis()
        self._analysis_source = False  # True while a real webcam is monitored (continuous analysis runs)
        self.behaviour: BehaviourMonitor | None = None
        self._scanner: ObjectScanner | None = None
        self._ov_scanner: ObjectScanner | None = None  # optional YOLO-World scan (Step 10)
        self._scene_scanner: ObjectScanner | None = None  # slow room scan with the larger detector
        self.seen_scene: tuple[float, list[SeenObject]] = (-1e9, [])
        self._scan_open = False  # fall-priority gate of the object scan (opens once the fall lane is fast)
        self.seen_objects: tuple[float, list[SeenObject]] = (-1e9, [])  # (clock time, objects) for the live boxes
        self.seen_extra: tuple[float, list[SeenObject]] = (-1e9, [])  # the YOLO-World scan's objects
        b = self.scfg.behaviour
        self._hist_coco: deque[set[str]] = deque(maxlen=max(1, b.confirm_window))  # labels of the last scans
        self._hist_extra: deque[set[str]] = deque(maxlen=max(1, b.confirm_window))
        self._hist_scene: deque[set[str]] = deque(maxlen=max(1, b.confirm_window))
        from hbu.perception.relations import RelationTracker

        self.relation_tracker = RelationTracker(self.cfg.relations)  # on / next to / near (addition B)
        self.relations: list[Any] = []
        from hbu.live.finder import ObjectFinder, SearchDetector

        self.finder = ObjectFinder(self.scfg.finder)  # where each searchable object was last seen
        self.search = SearchDetector(self.scfg.finder, self.scfg.fall.min_keypoint_conf)
        self.assist_messages: deque[dict[str, Any]] = deque(maxlen=10)  # spoken / shown assistance (Q8)
        from hbu.perception.around import HandWatcher

        self.hand_watch = HandWatcher(self.scfg.fall.min_keypoint_conf)  # requirement 4 and 6, from the pose
        self.hands: list[dict[str, Any]] = []
        self._observed: tuple[float, str] = (-1e9, "")  # last recorded "around the person" observation
        self._announced_t = -1e9
        self._slot = LatestFrame()
        self._source_checks_quality = True
        self.sinks: list[AlertSink] = []
        self.reset()

    # ------------------------------------------------------------------ set-up
    def reset(self) -> None:
        self.fall = FallMonitor(self.scfg.fall, clock=self.clock)
        if self._custom_sinks is None:
            for s in self.sinks:
                s.close()
        self.sinks = self._custom_sinks if self._custom_sinks is not None else self._default_sinks()
        self.alerts = AlertManager(self.scfg.alerts, self.sinks, self.time_scale, self.wall)
        siren = write_siren(self.cfg.path(self.cfg.output.dir) / "live" / "siren.wav")
        self.alarm = AlarmController(self.scfg.alarm, self.player, siren, self._speak_fn or self._speak_server)
        self.log: deque[dict[str, Any]] = deque(maxlen=200)
        self.log_count = 0
        self.events_on_disk = False  # live camera only: the event log is also kept per day (records)
        self.warnings: dict[str, str] = {}
        self.gestures: dict[int, HoldDetector] = {}
        self.actions = self._action_recognizer()
        self.person_actions: dict[int, str] = {}
        if self.behaviour is not None:
            self.behaviour.close()
        self.behaviour = self._behaviour()
        self.persons: list[PersonState] = []  # raw key points (the fall logic and the gestures use these)
        self.shown_persons: list[PersonState] = []  # smoothed key points: skeleton drawing and body actions
        self.visibility: dict[int, str] = {}  # e.g. "partly visible: legs not visible" (Step 11)
        self.smoother = KeypointSmoother(self.scfg.live.keypoint_smoothing, min_conf=self.scfg.fall.min_keypoint_conf)
        self.annotated: np.ndarray | None = None
        self._image: np.ndarray | None = None
        self._jpeg: bytes | None = None
        self.last_t: float | None = None
        self.last_frame_wall: float | None = None
        self.last_quality_t = -1e9
        self.frames = 0
        self.proc_times: deque[float] = deque(maxlen=30)
        self.frame_times: deque[float] = deque(maxlen=30)
        self.fall_wall: deque[float] = deque(maxlen=1000)  # real (clock) time of each processed frame

    def reload_settings(self) -> None:
        """Re-read configs/safety(.local).yaml and .env (after the setup wizard saved them)."""
        if self._scfg_from_file:
            old = self.scfg.live.pose_imgsz
            self.scfg = safety_config(self.cfg)
            if self.scfg.live.pose_imgsz != old:
                self._estimator = None
        if self._threads:
            self.stop(on_purpose=False)
        self.reset()

    def _action_recognizer(self) -> BodyActionRecognizer | None:
        a = self.scfg.actions
        if not a.enabled:
            return None
        if not hasattr(self, "_action_clf"):
            self._action_clf = BodyActionClassifier.load(self.cfg.path(a.model))  # None -> rules only
        settings = ActionSettings(
            min_conf=self.scfg.fall.min_keypoint_conf, smooth_s=a.smooth_s, rule_weight=a.rule_weight
        )
        return BodyActionRecognizer(self._action_clf, settings, mode=a.mode)

    def _behaviour(self) -> BehaviourMonitor | None:
        b = self.scfg.behaviour
        if not b.enabled:
            return None
        busy = lambda: self.task_lane is not None and self.task_lane.running  # noqa: E731
        return BehaviourMonitor(
            b, self.cfg.path(b.records_dir), self.fall_quiet, busy, self._behaviour_say, wall=self.wall
        )

    def _behaviour_say(self, text: str) -> None:
        self.assist(text, "reminder", speak=self.scfg.behaviour.speak)  # recorded as a prompt by assist()

    def _lane_say(self, text: str) -> None:
        """Voice of the optional live analysis lane: only when assist.output includes speech."""
        if self.cfg.assist.output in ("speech", "both"):
            self._speak_task(text)

    def _default_sinks(self) -> list[AlertSink]:
        return [JsonlSink(self.alerts_dir)]  # the alert log; the alarm itself is siren, voice and screen

    @property
    def estimator(self) -> PoseEstimator:
        if self._estimator is None:
            from hbu.pose.estimator import YoloPoseEstimator, weights_path

            if weights_path(self.cfg).is_file():  # local weights: no online checks or usage analytics
                os.environ.setdefault("YOLO_OFFLINE", "1")
            self._estimator = YoloPoseEstimator(self.cfg.updated({"perception": {"imgsz": self.scfg.live.pose_imgsz}}))
        return self._estimator

    def _speak_server(self, text: str) -> None:
        """Offline voice on this computer (pyttsx3 -> WAV -> winsound). One sound plays at a time, so a
        message pauses the buzzer and the buzzer resumes when the message has been spoken."""
        if not self.scfg.alarm.server_sound:
            return
        if self._tts is None:
            from hbu.assist.tts import TTSChain, TTSService, build_engines

            self._tts = TTSService(TTSChain(build_engines(["pyttsx3", "silent"])))
        stem = self.cfg.path(self.cfg.output.dir) / "live" / "speech" / f"msg_{len(self.alarm.messages) % 5}"

        def play(path: str | None) -> None:
            if not path:
                return
            self.player.play(path)
            if self.alarm.siren_on:
                self._resume_buzzer_after(path)

        self._tts.speak(text, stem, play)

    def _resume_buzzer_after(self, wav: str | Path) -> None:
        """Restart the looping buzzer once the spoken message (a WAV of known length) has played."""
        try:
            import wave

            with wave.open(str(wav), "rb") as w:
                seconds = w.getnframes() / float(w.getframerate() or 1)
        except (OSError, EOFError, wave.Error):
            seconds = 4.0

        def resume() -> None:
            if self.alarm.siren_on:
                self.player.play(self.alarm.siren_path, loop=True)

        timer = threading.Timer(seconds + 0.3, resume)
        timer.daemon = True
        timer.start()

    # ------------------------------------------------------------------ task assistant (fall has priority)
    def fall_quiet(self) -> bool:
        """True when no fall episode, siren or test alarm is active: only then may tasks speak or run."""
        if self.alarm.siren_on or self.alarm.test_until is not None:
            return False
        return not any(tr.in_episode for tr in self.fall.trackers.values())

    def fall_fps(self) -> float:
        span = (self.frame_times[-1] - self.frame_times[0]) if len(self.frame_times) > 1 else 0.0
        return (len(self.frame_times) - 1) / span if span > 0 else 0.0

    def fall_rate(self, window_s: float) -> float | None:
        """Fall-lane frames per second over the last ``window_s`` of real time (clock), also for
        video files; None while the monitor has run for less than the window."""
        w = self.fall_wall
        if not w:
            return None
        now = self.clock()
        if now - w[0] < window_s and len(w) < (w.maxlen or 0):
            return None
        return sum(1 for x in w if x > now - window_s) / window_s

    def _speak_task(self, text: str) -> None:
        """Task guidance voice: its own speech queue (never queued before a fall message), played
        only if still no fall episode is active when the audio is ready."""
        if not self.scfg.alarm.server_sound:
            return
        if self._task_tts is None:
            from hbu.assist.tts import TTSChain, TTSService, build_engines

            self._task_tts = TTSService(TTSChain(build_engines(["pyttsx3", "silent"])))
        stem = self.cfg.path(self.cfg.output.dir) / "live" / "speech" / f"task_{self.log_count % 5}"

        def play(path: str | None) -> None:
            if path and self.fall_quiet():
                self.player.play(path)

        self._task_tts.speak(text, stem, play)

    def _lane(self, pipeline_factory: Any = None) -> Any:
        from hbu.live.task_lane import TaskLane

        if self.task_lane is None or pipeline_factory is not None:
            if self.task_lane is not None:
                self.task_lane.stop()
            self.task_lane = TaskLane(
                self.cfg,
                self.scfg.tasks,
                self.fall_quiet,
                self._lane_say,
                self.fall_fps,
                pipeline_factory,
                self.clock,
                on_objects=self._lane_objects,
                fall_rate=self.fall_rate,
            )
        return self.task_lane

    def _lane_objects(self, t: float, seen: list[tuple[str, float, Any]]) -> None:
        """The analysis lane's detections feed the behaviour layer (its own scan is idle meanwhile)."""
        self._scan_result(t, [SeenObject(label.lower(), conf, box, t) for label, conf, box in seen])

    def _scan_result(self, t: float, objs: list[SeenObject]) -> None:
        """Detected objects: kept for the labelled boxes on the live view, and given to the behaviour layer."""
        self.seen_objects = (self.clock(), objs)
        self._hist_coco.append({o.label for o in objs})
        if self.behaviour is not None:
            self.behaviour.on_objects(t, objs)
        self._update_relations()

    def _update_relations(self) -> None:
        """Relations between the objects of the latest scans, smoothed over scans (addition B)."""
        if not self.cfg.relations.enabled:
            return
        from hbu.perception.relations import relations

        now = self.clock()
        self.relations = self.relation_tracker.update(relations(self._visible_objects(), self.cfg.relations), now)
        self.finder.update(self.relations, now)
        self._observe(now)

    def _main_person(self) -> PersonState | None:
        return max(self.persons, key=lambda p: p.bbox.area) if self.persons else None

    def _observe(self, now: float) -> None:
        """After a fresh scan: picked up / put down events, and what is around the person (requirement 11:
        observations recorded; the same list at most every 30 s)."""
        main = self._main_person()
        for text in self.hand_watch.scan_events(main, self._visible_objects()):
            self._record(self._now(), "observation", text)
        around = self.around()
        if around:
            from hbu.perception.around import around_text

            text = around_text(around[:6], you=False)
            last_t, last = self._observed
            if text != last and now - last_t >= 30.0:
                self._observed = (now, text)
                self._record(self._now(), "observation", text)

    def assist(self, text: str, kind: str = "assist", speak: bool = True) -> None:
        """Assistance as speech, text or both (``assist.output``, Q8). Speech uses the task voice: it is
        played only while no fall episode is active, so it never delays or replaces a fall warning."""
        self.assist_messages.append({"time": datetime.fromtimestamp(self.wall()).strftime("%H:%M:%S"),
                                     "text": text, "kind": kind})  # fmt: skip
        self._record(self._now(), "prompt", text, prompt_kind=kind)  # requirement 11: generated prompts kept
        if speak and self.cfg.assist.output in ("speech", "both") and self.fall_quiet():
            self._speak_task(text)

    def around(self) -> list[dict[str, Any]]:
        """Detected objects around the main person, nearest first, with "in the hand" / "on the ..." / "near"."""
        if not self.persons:
            return []
        from hbu.perception.around import objects_around

        main = max(self.persons, key=lambda p: p.bbox.area)
        return objects_around(main, self._visible_objects(), self.relations, self.scfg.behaviour.around_distance,
                              self.scfg.fall.min_keypoint_conf)  # fmt: skip

    def describe(self) -> str:
        """Live assistance without routines (requirement 9): the current activity and the objects in view,
        from the body action, the behaviour context and the object scan; only what was detected."""
        from hbu.live.behaviour import title

        parts: list[str] = []
        main = max(self.persons, key=lambda p: p.bbox.area) if self.persons else None
        action = self.person_actions.get(main.track_id) if main is not None else None
        beh = self.behaviour.current if self.behaviour is not None else None
        if beh and beh not in ("away", "unknown", "unclear", "lying_down", "sitting", "standing", "walking"):
            parts.append(f"You are {title(beh)}.")
        elif action in BODY_PHRASES:
            parts.append(BODY_PHRASES[action])
        elif action == "unclear" and main is not None:  # stated plainly (requirement 8), never "You are unclear."
            seen = self.visibility.get(main.track_id, "")
            why = f": {seen.replace('partly visible: ', '')}" if seen.startswith("partly visible") else ""
            parts.append(f"I can't tell your posture{why}.")
        around = self.around()
        if around:  # objects around the main person, nearest first (requirement 2)
            from hbu.perception.around import around_text

            parts.append(around_text(around[:5]))
            return " ".join(parts)
        names: list[str] = []
        for o in sorted(self._visible_objects(), key=lambda o: -o.conf):
            n = o.label.replace("_", " ")
            if n not in names and n != "person":
                names.append(n)
        if names:
            shown = [("an " if n[0] in "aeiou" else "a ") + n for n in names[:4]]
            listed = shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1]
            parts.append(f"I can see {listed}.")
        if self.relations:
            r = self.relations[0]
            parts.append(f"The {r.subject} is {r.relation} the {r.object}.")
        return " ".join(parts)

    def where(self, name: str) -> dict[str, Any]:
        """The "Where are my ...?" button (N3): a location only from recent relations above the threshold."""
        if name.lower() not in self.scfg.finder.objects:
            raise ValueError(f"Not a searchable object: {name!r}; choose from {sorted(self.scfg.finder.objects)}")
        text, found = self.finder.where(name, self.clock())
        self.assist(text, "where")
        return {"object": name.lower(), "text": text, "found": found}

    def _searching(self, t: float, persons: list[PersonState]) -> None:
        """Searching recognised (proposed definition): say the known locations, at most every cooldown."""
        f = self.scfg.finder
        if not f.enabled or not persons:
            return
        main = max(persons, key=lambda p: p.bbox.area)
        started = self.search.update(t, main.pose, self.person_actions.get(main.track_id))
        if not started:
            return
        self._record(t, "behaviour", "searching recognised")
        if not f.announce or self.clock() - self._announced_t < f.announce_cooldown_s:
            return
        now = self.clock()
        found = [txt for txt, ok in (self.finder.where(n, now) for n in f.objects) if ok]
        if found:
            self._announced_t = now
            self.assist("Are you looking for something? " + " ".join(found), "searching")

    def _scene_result(self, t: float, objs: list[SeenObject]) -> None:
        self.seen_scene = (self.clock(), objs)
        self._hist_scene.append({o.label for o in objs})
        if self.behaviour is not None:
            self.behaviour.on_objects(t, objs)
        self._update_relations()

    def _extra_result(self, t: float, objs: list[SeenObject]) -> None:
        self.seen_extra = (self.clock(), objs)
        self._hist_extra.append({o.label for o in objs})
        if self.behaviour is not None:
            self.behaviour.on_objects(t, objs)
        self._update_relations()

    def _scan_gate(self) -> bool:
        """Fall priority for the object scan, as for the analysis lane: paused while the fall lane's rate
        over ``tasks.gate_window_s`` is below ``min_fall_fps``, resumed at ``resume_fall_fps``."""
        from hbu.live.task_lane import fall_gate_step

        t = self.scfg.tasks
        if t.gate_window_s <= 0:
            return True
        self._scan_open = fall_gate_step(
            self._scan_open, self.fall_rate(t.gate_window_s), t.min_fall_fps, t.resume_fall_fps
        )
        return self._scan_open

    def _fresh_objects(self) -> list[SeenObject]:
        """Objects of the latest scans while still fresh (2.5 scan periods, at least 2 s); an extra-object
        box overlapping a COCO box is dropped (no double boxes)."""
        from hbu.perception.open_vocab import merge_objects, off_person

        b, now = self.scfg.behaviour, self.clock()
        parts = []
        for (at, objs), every in ((self.seen_objects, b.scan_interval_s), (self.seen_scene, b.scene_scan_interval_s),
                                  (self.seen_extra, b.open_vocab_interval_s)):  # fmt: skip
            parts.append(objs if now - at <= max(2.0, 2.5 * every) else [])
        from dataclasses import replace

        need = self.scfg.behaviour.confirm_scans
        hists = (self._hist_coco, self._hist_scene, self._hist_extra)

        def sure(label: str, own: deque) -> bool:  # repeated scans, or another detector agrees in its latest scan
            return sum(label in h for h in own) >= need or any(h is not own and h and label in h[-1] for h in hists)

        coco = [replace(o, sure=sure(o.label, self._hist_coco)) for o in parts[0]]
        scene = [replace(o, sure=sure(o.label, self._hist_scene)) for o in parts[1]]
        extra = [replace(o, sure=sure(o.label, self._hist_extra)) for o in parts[2]]
        return merge_objects(merge_objects(coco, scene), off_person(extra, self.persons))

    def _visible_objects(self) -> list[SeenObject]:
        """Only the objects seen clearly ("visible"); "possibly" ones are shown with "?" but never described."""
        return [o for o in self._fresh_objects() if o.sure]

    def live_boxes(self) -> list[SeenObject]:
        """The labelled boxes for the live view (behaviour.show_boxes)."""
        return self._fresh_objects() if self.scfg.behaviour.show_boxes else []

    def start_task(self, routine: str, pipeline_factory: Any = None, threaded: bool = True) -> dict[str, Any]:
        """``routine`` = a routine id, or ``""`` for continuous analysis without a routine (C1)."""
        if not self.scfg.tasks.enabled:
            raise ValueError("The task assistant is switched off in configs/safety.yaml (tasks.enabled)")
        out = self._lane(pipeline_factory).start(routine, threaded=threaded)
        text = f"routine started: {out.get('title', routine)}" if routine else "live analysis started"
        self._record(self._now(), "task", text)
        return out

    def start_analysis(self, pipeline_factory: Any = None, threaded: bool = True, for_camera: bool = False) -> None:
        """Continuous live analysis (C1, Q12). Never raises: a failure here must not touch the fall lane.
        ``for_camera``: started with a webcam; if monitoring stopped meanwhile, the lane stops again."""
        t = self.scfg.tasks
        if not (t.enabled and t.analysis) or (self.task_lane is not None and self.task_lane.running):
            return
        try:
            self.start_task("", pipeline_factory, threaded)
        except Exception as exc:
            log.exception("Live analysis could not start")
            self._record(self._now(), "warning", f"live analysis could not start: {type(exc).__name__}")
            return
        if for_camera and not self._analysis_source and self.task_lane is not None and self.task_lane.analysing:
            self.task_lane.stop()  # monitoring was stopped while the models were loading

    def stop_task(self) -> dict[str, Any]:
        if self.task_lane is not None and self.task_lane.running:
            title = self.task_lane.status().get("title")
            analysing = self.task_lane.analysing
            self.task_lane.stop()
            self._record(self._now(), "task", "live analysis stopped" if analysing else f"routine stopped: {title}")
            if not analysing and self._analysis_source and self._threads:
                self.start_analysis(for_camera=True)  # back to continuous analysis after a routine
        return self.task_status()

    def task_status(self) -> dict[str, Any]:
        if self.task_lane is None:
            from hbu.live.task_lane import routine_titles

            return {"running": False, "routine": None, "routines": routine_titles(self.cfg)}
        return self.task_lane.status()

    def _record(self, now: float, kind: str, text: str, **extra: Any) -> None:
        self.log_count += 1
        item = {"n": self.log_count, "t": round(now, 2), "kind": kind}
        when = datetime.fromtimestamp(self.wall())
        self.log.append({**item, "time": when.strftime("%H:%M:%S"), "text": text, **extra})
        if self.events_on_disk and self.scfg.records.save_live_events:
            self.records().append_event({"kind": kind, "text": text, **extra}, when)  # never raises

    def records(self) -> Records:
        s = self.scfg
        return Records(self.cfg.path(self.cfg.output.dir) / "records" / "analyses",
                       self.cfg.path(s.behaviour.records_dir), s.records.keep_days)  # fmt: skip

    # ------------------------------------------------------------------ core (explicit time)
    def _seconds_to_alarm(self, pid: int) -> float | None:
        tr = self.fall.trackers.get(pid)
        if tr is None or tr.fall_t is None or self.last_t is None:
            return None
        return tr.fall_t + tr.thresholds()[2] - self.last_t

    def _handle(self, events: list[FallEvent], now: float) -> None:
        for e in events:
            self._record(now, "state", e.reason, state=e.state.value, person=e.person_id)
            log.info("person %s: %s (%s)", e.person_id, e.state.value, e.reason)
        self.alarm.on_events(events, now, self._seconds_to_alarm)
        self.alarm.tick(now, self.episode_active())
        if self._image is not None:
            self._annotate(self._image)  # drawn before the alerts: the snapshot shows the current state
        for a in self.alerts.handle(events, now, snapshot=self._snapshot):
            self._record(now, "alert", f"{a.kind} alert raised", incident=a.incident_id)

    def process(self, image: np.ndarray | None, t: float, persons: list[PersonState] | None = None) -> list[FallEvent]:
        """One frame at monitor time ``t``. ``persons`` skips the pose model (SYNTHETIC/tests)."""
        with self._lock:
            started = time.perf_counter()
            if persons is None:
                persons = self.estimator.estimate(image)
            self.last_t = t
            self.persons = persons
            self.frames += 1
            self.frame_times.append(t)
            self.fall_wall.append(self.clock())
            if image is not None:
                self._image = image  # kept in memory only, never written
                self._quality(image, t)
            events = self.fall.update(persons, now=t)
            events += self._gestures(persons, t)
            self.shown_persons = self.smoother.smooth(persons)
            mc = self.scfg.fall.min_keypoint_conf
            self.visibility = {p.track_id: visibility_text(missing_parts(p.pose, mc)) for p in persons}
            if self.actions is not None:
                self.person_actions = self.actions.update(self.shown_persons, t, self.frames)
            self._searching(t, self.shown_persons)
            main = max(self.shown_persons, key=lambda p: p.bbox.area) if self.shown_persons else None
            self.hands = self.hand_watch.hands(self.clock(), main, self._visible_objects())
            self._handle(events, t)
            self.proc_times.append(time.perf_counter() - started)
        # after the fall logic and outside its lock: the advisory layers can never delay it
        if self.behaviour is not None:
            try:
                self.behaviour.update(t, persons, self.person_actions)
            except Exception:
                log.exception("Behaviour layer error")
        if self._scanner is not None and not (self.task_lane is not None and self.task_lane.running):
            self._scanner.submit(image, t)
        if self._ov_scanner is not None:
            self._ov_scanner.submit(image, t)
        if self._scene_scanner is not None:
            self._scene_scanner.submit(image, t)
        if self.task_lane is not None:
            self.task_lane.submit(image, t, persons)
        return events

    def idle(self, t: float, persons: list[PersonState] | None = None) -> list[FallEvent]:
        """No new frame: advance the timers. ``persons`` = keep seeing these (video ended)."""
        with self._lock:
            self.last_t = t
            events = self.fall.update(persons or [], now=t)
            self._handle(events, t)
            return events

    def episode_active(self) -> bool:
        return any(tr.in_episode for tr in self.fall.trackers.values())

    def _gestures(self, persons: list[PersonState], t: float) -> list[FallEvent]:
        """Both arms raised = "I AM OK": during an episode, and for a latched buzzer after the
        person got up (N2: only "I AM OK" stops it once the check-in was reached)."""
        lv, events = self.scfg.live, []
        for p in persons:
            tr = self.fall.trackers.get(p.track_id)
            in_episode = tr is not None and tr.in_episode
            if not in_episode and not self.alarm.latched:
                self.gestures.pop(p.track_id, None)
                continue
            det = self.gestures.setdefault(p.track_id, HoldDetector(lv.arms_up_s))
            if det.update(t, arms_raised(p.pose, lv.arms_up_margin, self.scfg.fall.min_keypoint_conf)):
                self._record(t, "cancel", "both arms raised: I am OK", source="arms raised", person=p.track_id)
                if in_episode:
                    events += self.fall.cancel(p.track_id, now=t)
                if not self.episode_active():
                    self.alarm.dismiss()
        return events

    def cancel(self, source: str = "button", t: float | None = None, person_id: int | None = None) -> dict[str, Any]:
        """The person (or a helper) says they are OK."""
        with self._lock:
            t = self._now() if t is None else t
            test = self.alarm.cancel_test()
            latched = self.alarm.latched and self.alarm.siren_on
            events = self.fall.cancel(person_id, now=t)
            self._record(t, "cancel", f"I am OK ({source})", source=source)
            self._handle(events, t)
            if not self.episode_active():
                self.alarm.dismiss()  # a latched buzzer after the person got up stops here too
            return {"cancelled": len(events), "test_alarm_stopped": test, "buzzer_stopped": latched}

    def test_alarm(self, t: float | None = None) -> None:
        with self._lock:
            t = self._now() if t is None else t
            self.alarm.test_alarm(t)
            self._record(t, "test", "test alarm (siren and banner)")

    # ------------------------------------------------------------------ helpers
    def _quality(self, image: np.ndarray, t: float) -> None:
        if not self._source_checks_quality or t - self.last_quality_t < self.scfg.live.quality_every_s:
            return
        self.last_quality_t = t
        q = frame_quality(image, self.scfg.live.dark_mean, self.scfg.live.blocked_std)
        if q and self.warnings.get("image") != q:
            self._record(t, "warning", q)
        if q:
            self.warnings["image"] = q
        else:
            self.warnings.pop("image", None)

    def _annotate(self, image: np.ndarray) -> None:
        self.annotated = draw_live(
            image, self.shown_persons, self.status(brief=True), self.live_boxes(), self.cfg.overlay.max_object_labels
        )
        ok, buf = cv2.imencode(".jpg", self.annotated, [cv2.IMWRITE_JPEG_QUALITY, self.scfg.live.jpeg_quality])
        if ok:
            self._jpeg = buf.tobytes()

    def _snapshot(self) -> str | None:
        """The one image kept: the annotated frame at ALARM."""
        if not self.scfg.alarm.snapshot or self.annotated is None:
            return None
        path = self.alerts_dir / "snapshots" / f"alarm_{datetime.fromtimestamp(self.wall()):%Y%m%d_%H%M%S}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), self.annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return str(path)

    def jpeg(self) -> bytes | None:
        return self._jpeg

    def _now(self) -> float:
        return self.last_t if self.last_t is not None else 0.0

    # ------------------------------------------------------------------ status
    def status(self, brief: bool = False) -> dict[str, Any]:
        now = self._now()
        persons = self.fall.status(now)
        states = [S(p["state"]) for p in persons] or [S.MONITORING]
        top = min(states, key=SEVERITY.index)
        countdown, nxt = None, None
        for tr in self.fall.trackers.values():
            if tr.in_episode and tr.level < 3 and tr.state != S.POSSIBLE_FALL:
                left = tr.fall_t + tr.thresholds()[tr.level] - now  # type: ignore[operator]
                if countdown is None or left < countdown:
                    countdown, nxt = max(0.0, round(left, 1)), NEXT_STEP[tr.level]
        beh = self.behaviour
        activity = beh.current if beh is not None and beh.current not in (None, "away", "unknown") else None
        main_id = beh.main_id if beh is not None else None
        out: dict[str, Any] = {
            "state": top.value,
            "countdown_s": countdown,
            "next_step": nxt,
            "persons": [
                {
                    **p,
                    "action": self.person_actions.get(p["person_id"]),
                    "visibility": self.visibility.get(p["person_id"], ""),
                    "activity": activity if p["person_id"] == main_id else None,
                }
                for p in persons
            ],
            "time_scale": self.time_scale,
            "cancel_key": self.scfg.live.cancel_key,
            "warnings": list(self.warnings.values()),
            "hand_object": self.task_lane.status().get("hand_object") if self.task_lane is not None else None,
            "relations": [r.to_dict() for r in self.relations],
            "description": self.describe(),
            "around": self.around(),
            "possibly": sorted({o.label for o in self._fresh_objects() if not o.sure}),
            "hands": self.hands,
            "finder": {
                "enabled": self.scfg.finder.enabled,
                "objects": list(self.scfg.finder.objects),
                "searching": self.search.searching,
                "messages": list(self.assist_messages)[-3:],
                "output": self.cfg.assist.output,
            },
            **self.alarm.status(),
        }
        if brief:
            return out
        proc = list(self.proc_times)
        span = (self.frame_times[-1] - self.frame_times[0]) if len(self.frame_times) > 1 else 0.0
        out.update(
            {
                "running": any(th.is_alive() for th in self._threads),
                "wanted": self.wanted,
                "source_spec": self.source_spec,
                "source": self.source_name,
                "accelerated": self.time_scale != 1.0,
                "t": round(now, 1),
                "camera": self._capture.state if self._capture else "stopped",
                "camera_backend": getattr(self._capture.source, "backend_used", None) if self._capture else None,
                "camera_error": getattr(self._capture.source, "last_error", None) if self._capture else None,
                "fps": {
                    "processed": round((len(self.frame_times) - 1) / span, 1) if span > 0 else 0.0,
                    "process_ms": round(1000 * sum(proc) / len(proc)) if proc else None,
                    "dropped": self._slot.dropped if self._threads else 0,
                },
                "alerts": {
                    "sinks": [s.status() for s in self.sinks],
                    "active_incidents": len(self.alerts.incidents),
                },
                "events": list(self.log)[-30:],
                "body_events": [e.to_dict() for e in self.actions.events[-10:]] if self.actions else [],
                "task": self.task_status(),
                "behaviour": self.behaviour_status(),
                "disclaimer": DISCLAIMER,
            }
        )
        return out

    def behaviour_status(self) -> dict[str, Any]:
        if self.behaviour is None:
            return {"enabled": False}
        out = {"enabled": True, **self.behaviour.status()}
        sc = self._scanner
        out["scan"] = {
            "running": sc is not None,
            "ms": round(sum(sc.scan_ms) / len(sc.scan_ms)) if sc and sc.scan_ms else None,
            "error": sc.error if sc else None,
            "interval_s": self.scfg.behaviour.scan_interval_s,
            "paused": sc is not None and self.scfg.tasks.gate_window_s > 0 and not self._scan_open,
        }
        sc2 = self._scene_scanner
        out["scene_scan"] = {
            "running": sc2 is not None,
            "ms": round(sum(sc2.scan_ms) / len(sc2.scan_ms)) if sc2 and sc2.scan_ms else None,
            "error": sc2.error if sc2 else None,
        }
        ov = self._ov_scanner
        out["open_vocab_scan"] = {
            "running": ov is not None,
            "ms": round(sum(ov.scan_ms) / len(ov.scan_ms)) if ov and ov.scan_ms else None,
            "error": ov.error if ov else None,
        }
        out["records_saved"] = self.behaviour.persist
        return out

    def behaviour_history(self, days: int = 7) -> list[dict[str, Any]]:
        return self.behaviour.history(days) if self.behaviour is not None else []

    # ------------------------------------------------------------------ threads
    def start(self, source: int | str | FrameSource = 0, time_scale: float = 1.0) -> dict[str, Any]:
        self.stop(on_purpose=False)
        src = source if isinstance(source, FrameSource) else make_source(source, self.scfg)
        if time_scale <= 0:
            raise ValueError("time_scale must be positive")
        if src.live and time_scale != 1.0:
            raise ValueError("time_scale only works with a video file: a webcam runs in real time")
        self.time_scale = time_scale
        self.reset()
        self.source_name = src.name
        self.source_spec = None if isinstance(source, FrameSource) else str(source)
        self.wanted = True
        self._source_checks_quality = src.check_quality
        if time_scale != 1.0:
            alarm_s = self.scfg.fall.timeline.alarm_s / time_scale
            msg = f"TEST RUN: clock accelerated x{time_scale:g} (the alarm timeline runs {time_scale:g}x faster: "
            msg += f"the {self.scfg.fall.timeline.alarm_s:g} s alarm comes after {alarm_s:.0f} s)"
            log.warning(msg)
            self._record(0.0, "warning", msg)
            self.warnings["clock"] = f"test clock x{time_scale:g}"
        self._stop.clear()
        self._slot = LatestFrame()
        lv = self.scfg.live
        self._capture = CaptureThread(
            src, self._slot, self.clock, lv.reconnect_min_s, lv.reconnect_max_s, lv.max_process_fps, time_scale
        )
        self._capture.start()
        self.events_on_disk = bool(src.live)  # event log on disk only for a live camera
        self._analysis_source = isinstance(src, CameraSource)  # a real webcam (never fakes, files or tests)
        if self._analysis_source:
            # model loading takes seconds: in the background, so the fall lane starts at once
            threading.Thread(target=lambda: self.start_analysis(for_camera=True), name="analysis-start",
                             daemon=True).start()  # fmt: skip
        if self.behaviour is not None:
            self.behaviour.set_persist(src.live)  # daily records only for a live camera
            busy = lambda: self.task_lane is not None and self.task_lane.running  # noqa: E731
            self._scan_open = False
            self._scanner = ObjectScanner(
                self.cfg, self.scfg.behaviour, lambda: self.fall_quiet() and not busy() and self._scan_gate(),
                self._scan_result, clock=self.clock, threads=self.scfg.tasks.analysis_threads,
            )  # fmt: skip
            self._scanner.start()
            from hbu.perception.detector_tracker import offline_or_live

            scene_ok = offline_or_live(self.cfg.detector, self.cfg.path(self.cfg.detector.weights_dir))
            if self.scfg.behaviour.scene_scan and scene_ok == self.cfg.detector.offline_model:  # bundled weights only
                self._scene_scanner = ObjectScanner(
                    self.cfg, self.scfg.behaviour, lambda: self.fall_quiet() and self._scan_gate(),
                    self._scene_result, clock=self.clock, threads=self.scfg.tasks.analysis_threads, scene=True,
                )  # fmt: skip
                self._scene_scanner.start()
            if self.scfg.behaviour.open_vocab_scan:  # optional, slower, same fall gate (shared state)
                self._ov_scanner = ObjectScanner(
                    self.cfg, self.scfg.behaviour, lambda: self.fall_quiet() and self._scan_gate(),
                    self._extra_result, clock=self.clock, threads=self.scfg.tasks.analysis_threads, open_vocab=True,
                )  # fmt: skip
                self._ov_scanner.start()
        th = threading.Thread(target=self._loop, args=(src,), name="fall-processing", daemon=True)
        th.start()
        self._threads = [th]
        self._record(0.0, "start", f"monitoring {src.name}")
        log.info("Live monitor started on %s", src.name)
        return self.status()

    def stop(self, on_purpose: bool = True) -> None:
        if on_purpose:
            self.wanted = False
        self._stop.set()
        if self._capture is not None:
            self._capture.stop()
        for th in self._threads:
            th.join(timeout=5)
        self._threads = []
        for sc in (self._scanner, self._ov_scanner, self._scene_scanner):
            if sc is not None:
                sc.stop()
        self._scanner = self._ov_scanner = self._scene_scanner = None
        if self.behaviour is not None:
            self.behaviour.close()
        if self.task_lane is not None and self.task_lane.analysing:
            self.task_lane.stop()  # continuous analysis follows the monitor (a routine stays as before)
        self._analysis_source = False
        self.alarm.stop_siren()

    def close(self) -> None:
        self.stop()
        if self.task_lane is not None:
            self.task_lane.stop()
        if self._task_tts is not None:
            self._task_tts.close()
        for s in self.sinks:
            s.close()
        if self._tts is not None:
            self._tts.close()

    def _warm_up(self) -> None:
        """Load the pose model before the first frame (a cold start can take ~30 s on a CPU)."""
        self.warnings["model"] = "loading the pose model (the first start can take about 30 s)"
        try:
            self.estimator.estimate(np.zeros((self.scfg.live.frame_height, self.scfg.live.frame_width, 3), np.uint8))
        except Exception as exc:  # reported in the status; processing will retry per frame
            self.warnings["model"] = f"pose model unavailable: {type(exc).__name__}"
            log.exception("Pose model warm-up failed")
            return
        self.warnings.pop("model", None)
        self._record(self._now(), "info", "pose model ready")

    def _loop(self, src: FrameSource) -> None:
        lv = self.scfg.live
        min_dt = 1.0 / lv.max_process_fps if lv.max_process_fps > 0 else 0.0
        t_end: float | None = None
        wall_end = 0.0
        if not isinstance(src, SkeletonSource):
            self._warm_up()
        while not self._stop.is_set():
            try:
                fr = self._slot.get(timeout=lv.frozen_tick_s)
                if fr is not None:
                    began = self.clock()
                    self.last_frame_wall = began
                    self.warnings.pop("stale", None)
                    self.process(fr.image, fr.t, fr.meta.get("persons"))
                    if src.live and min_dt:
                        self._stop.wait(max(0.0, min_dt - (self.clock() - began)))
                    continue
                if not src.live and self._capture is not None and self._capture.ended.is_set():
                    if t_end is None:  # video finished: hold the last frame, the clock keeps running
                        t_end, wall_end = self._now(), self.clock()
                        self._record(t_end, "info", "video ended: last frame held, clock continues")
                    self.idle(t_end + (self.clock() - wall_end) * self.time_scale, self.persons)
                elif src.live:
                    now = self.clock()
                    if self.last_frame_wall is not None and now - self.last_frame_wall > lv.stale_frame_s:
                        if "stale" not in self.warnings:
                            self._record(now, "warning", "camera not delivering frames")
                        self.warnings["stale"] = "camera not delivering frames (reconnecting)"
                    self.idle(now)  # timers keep running; an unseen fallen person becomes PERSON_LOST
            except Exception:  # keep monitoring whatever happens to one frame
                log.exception("Live monitor processing error")
                self._stop.wait(0.5)
