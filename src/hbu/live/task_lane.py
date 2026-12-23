"""Live analysis on the monitor's frames: continuously without a routine (C1, Q12), or a routine
(Make tea, Brush teeth, Take medicine; dormant in the app since Q3).

Analysis mode (``routine == ""``) runs the same pipeline without the task state machine:
objects, hands, interactions, activities and descriptions, at ``tasks.analysis_fps``. The objects
it sees are also handed to the behaviour layer (phone, computer, book contexts).

The fall monitor owns the camera. After it has processed a frame (pose, fall logic, body
actions) it hands the frame to this lane, which keeps only the newest one and runs the
existing task pipeline on it in its own thread: person/object detection and tracking,
hand landmarks, hand-object interactions, activity recognition, the task state machine,
the optional VLM check (offline mock by default) and the feedback manager.

Priority: the fall alarm always wins. The lane pauses completely while any fall episode,
the siren or a test alarm is active, and while the fall lane's rate over the last
``gate_window_s`` (real time) is below ``min_fall_fps``; it resumes once that rate is at least
``resume_fall_fps``. Its detector runs on at most ``analysis_threads`` CPU threads (a per-thread
torch limit, so the fall lane keeps its own threads), and its voice is played only while no fall
episode is active, through a separate speech queue, so it can never delay, replace or mute a fall warning.

Timing: the task pipeline counts frames, so the lane runs at a fixed nominal rate
(``tasks.fps``, default 5; capped per routine by ``tasks.routine_fps``, e.g. 2 for brushing and
medicine) and the activity windows are scaled to it (1.33 s windows as in the 15 fps offline
pipeline). Objects are detected at most every ``detect_interval_s`` and
hands every ``hands_interval_s`` (real time; tracked or reused in between), and
``max_cpu_share`` caps how much of the time the lane may be busy. Timestamps are real time.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np

from hbu.config import Config
from hbu.pipeline import PerceptionStage, Pipeline
from hbu.safety.config import TasksCfg
from hbu.schemas import FrameContext, PersonState

log = logging.getLogger(__name__)

FALL_GATE_REASON = "Live analysis paused: keeping the fall monitor fast"
FALL_CHECK_REASON = "Live analysis paused while the fall check is running"
SPOKEN = ("safety", "correction", "guidance")  # descriptive captions are shown, not spoken
BASE_FPS = 15.0  # rate the activity windows and the classifier were designed for


def routine_titles(cfg: Config) -> dict[str, str]:
    from hbu.assist.task_guidance import list_routines

    return {k: r.title for k, r in list_routines(cfg.path(cfg.assist.tasks_dir)).items()}


def lane_config(
    cfg: Config,
    routine: str,
    task_fps: float,
    imgsz: int | None = None,
    vlm: list[str] | None = None,
    detect_stride: int = 1,
    detect_interval_s: float = 0.0,
    hands_interval_s: float = 0.0,
) -> Config:
    """The offline task pipeline's settings, scaled to the live lane's nominal rate."""
    k = task_fps / BASE_FPS  # every frame count below means the same real time as at 15 fps

    def frames(n: int, low: int = 1) -> int:
        return max(low, int(round(n * k)))

    a, m, tr, it = cfg.activity, cfg.motion, cfg.tracker, cfg.interaction
    return cfg.updated(
        {
            "assist": {"active_task": routine, "modalities": {"audio": False}},
            "output": {"save_audio": False, "save_video": False},
            "video": {"fps_target": task_fps},
            "activity": {"window_size": frames(a.window_size, 4), "stride": frames(a.stride)},
            "motion": {
                "window": frames(m.window, 6),
                "still_speed": m.still_speed / k,  # per-frame displacement grows as the rate drops
                "periodicity_min_lag": frames(m.periodicity_min_lag, 2),
                "periodicity_max_lag": frames(m.periodicity_max_lag, 4),
            },
            "tracker": {
                "history_len": frames(tr.history_len, 10),
                "ghost_frames": frames(tr.ghost_frames, 2),
                "velocity_frames": frames(tr.velocity_frames, 2),
            },
            "interaction": {
                "min_start_frames": frames(it.min_start_frames),
                "min_end_frames": frames(it.min_end_frames),
            },
            "perception": {
                "mode": "real",
                "imgsz": imgsz or cfg.perception.imgsz,
                "detect_stride": detect_stride,
                "detect_interval_s": detect_interval_s,
            },
            "hands": {"interval_s": hands_interval_s},
            "pose": {"enabled": False},  # body keypoints come from the fall lane (shared)
            "detector": {"open_vocab": {"video_extra": False}, "use_offline_model": False},  # the live lane stays light
            "vlm": {"backends": list(vlm) if vlm is not None else ["mock"]},  # offline by default
        }
    )


def fall_gate_step(is_open: bool, rate: float | None, low: float, high: float) -> bool:
    """Hysteresis of the fall-priority gate: closes below ``low`` fall-lane fps, reopens at ``high``;
    ``rate`` None (too little history) keeps the current state."""
    if rate is None:
        return is_open
    if is_open and rate < low:
        return False
    if not is_open and rate >= high:
        return True
    return is_open


def limit_threads(n: int) -> dict[str, Any]:
    """Caps the CPU threads of the models run by the calling thread, and reports what took effect.

    torch's limit applies to the calling thread only (OpenMP and MKL keep it per thread), so the
    fall lane's pose model keeps its own threads. MediaPipe's hand landmarker has no thread setting.
    """
    out: dict[str, Any] = {"detector": None, "hands": "not limited (MediaPipe has no thread setting)"}
    if n <= 0:
        return out
    try:
        import torch
    except ImportError:
        return out
    torch.set_num_threads(n)
    out["detector"] = torch.get_num_threads()
    return out


class SharedPosePerception(PerceptionStage):
    """Wraps the task pipeline's perception and attaches the fall lane's body keypoints to the
    persons it found (by box overlap), so the pose model runs once for both lanes."""

    name = "perception"

    def __init__(self, inner: PerceptionStage, pose_persons: Callable[[], list[PersonState]], min_iou: float = 0.3):
        self.inner = inner
        self.pose_persons = pose_persons
        self.min_iou = min_iou

    def start(self, source, run_dir) -> None:
        self.inner.start(source, run_dir)

    def process(self, ctx: FrameContext, frame: np.ndarray | None) -> None:
        self.inner.process(ctx, frame)
        posed = [p for p in self.pose_persons() if p.pose is not None]
        for p in ctx.persons:
            if p.pose is not None or not posed:
                continue
            ious = [p.bbox.iou(q.bbox) for q in posed]
            best = int(np.argmax(ious))
            if ious[best] >= self.min_iou:
                p.pose = posed[best].pose

    def finalize(self) -> dict[str, Any]:
        return self.inner.finalize()

    def close(self) -> None:
        self.inner.close()


class TaskLane:
    def __init__(
        self,
        cfg: Config,
        tcfg: TasksCfg,
        quiet: Callable[[], bool],
        say: Callable[[str], None] | None = None,
        fall_fps: Callable[[], float] | None = None,
        pipeline_factory: Callable[[Config], Pipeline] | None = None,
        clock: Callable[[], float] = time.monotonic,
        on_objects: Callable[[float, list[tuple[str, float, Any]]], None] | None = None,
        fall_rate: Callable[[float], float | None] | None = None,
    ) -> None:
        self.cfg, self.tcfg = cfg, tcfg
        self.quiet = quiet  # True when no fall episode / siren / test alarm is active
        self.say = say
        self.fall_fps = fall_fps
        self.pipeline_factory = pipeline_factory
        self.clock = clock
        self.on_objects = on_objects  # (t, [(detector label, confidence, box)]) after each lane frame
        self.fall_rate = fall_rate  # fall-lane frames/s over the last N s of real time; None = too little history
        self.threads: dict[str, Any] = {}
        self.routine: str | None = None
        self.pipe: Pipeline | None = None
        self.pose_persons: list[PersonState] = []
        self._latest: tuple[np.ndarray | None, float] | None = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._generation = 0
        self._reset_state()

    def _reset_state(self) -> None:
        self.frame_idx = 0
        self.last_ctx: FrameContext | None = None
        self.messages: deque[dict[str, Any]] = deque(maxlen=self.tcfg.max_messages)
        self.paused = False
        self.pause_reason = ""
        self.backoff = 1  # process every n-th submitted frame when the fall lane is slow
        self.gate_open = self.fall_rate is None  # closed until the fall lane has shown it is fast enough
        self._submitted = 0
        self.proc_times: deque[float] = deque(maxlen=20)
        self.ts: deque[float] = deque(maxlen=20)
        self.started_t: float | None = None
        self.finished_t: float | None = None

    # ------------------------------------------------------------------ control
    def build(self, routine: str) -> Pipeline:
        t = self.tcfg
        analysis = not routine  # the continuous analysis runs lighter than a routine
        lcfg = lane_config(
            self.cfg,
            routine,
            t.fps_for(routine),
            t.analysis_imgsz if analysis else t.imgsz,
            t.vlm_backends,
            max(1, t.analysis_detect_every) if analysis else t.detect_stride,
            t.detect_interval_s,
            t.hands_interval_s,
        )
        if self.pipeline_factory is not None:
            return self.pipeline_factory(lcfg)
        from hbu.factory import build_perception, build_stages
        from hbu.perception.vocabulary import load_vocabulary

        perception = SharedPosePerception(build_perception(lcfg, load_vocabulary(lcfg)), lambda: self.pose_persons)
        return Pipeline(lcfg, build_stages(lcfg, perception=perception), annotator=None)

    def start(self, routine: str, threaded: bool = True) -> dict[str, Any]:
        """``routine`` = a routine id, or ``""`` for continuous analysis without a routine."""
        titles = routine_titles(self.cfg)
        if routine and routine not in titles:
            raise ValueError(f"Unknown routine {routine!r}; choose from {sorted(titles)}")
        self.stop()
        generation = self._generation
        self._stop.clear()  # before loading: a stop() from now on is never undone
        with self._lock:
            self._reset_state()
            self.routine = routine
            self.pipe = self.build(routine)  # loads the models (seconds)
            self.pipe.start(0, None)  # a camera (int source): real perception
            self.started_t = None
            if self._generation != generation:  # stop() was called while the models were loading
                self.pipe.close()
                self.pipe, self.routine = None, None
                return self.status()
            if threaded:
                self._thread = threading.Thread(target=self._loop, name="task-lane", daemon=True)
                self._thread.start()
        log.info("Live analysis lane started: %s", routine or "no routine (continuous analysis)")
        return self.status()

    def stop(self) -> None:
        self._generation += 1  # a start() still loading its models sees this and gives up
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():  # a stop during start: not started yet
            self._thread.join(timeout=10)
        self._thread = None
        with self._lock:
            if self.pipe is not None:
                try:
                    self.pipe.finish()
                finally:
                    self.pipe.close()
            self.pipe = None
            self.routine = None

    @property
    def fps(self) -> float:
        """Nominal rate of the running routine (``tasks.routine_fps`` caps it per routine)."""
        return self.tcfg.fps_for(self.routine)

    @property
    def running(self) -> bool:
        return self.routine is not None

    @property
    def analysing(self) -> bool:
        """Continuous analysis without a routine (C1)."""
        return self.routine == ""

    # ------------------------------------------------------------------ frames
    def submit(self, image: np.ndarray | None, t: float, pose_persons: list[PersonState]) -> None:
        """Called by the fall lane after each processed frame (never blocks it)."""
        if not self.running:
            return
        self.pose_persons = pose_persons
        self._submitted += 1
        with self._cond:
            self._latest = (image, t)
            self._cond.notify()

    def _fall_gate(self) -> bool:
        """Hard gate: closes while the fall lane's rate over ``gate_window_s`` is below
        ``min_fall_fps``, opens again once it is at least ``resume_fall_fps``."""
        if self.fall_rate is None or self.tcfg.gate_window_s <= 0:  # 0 = gate off
            return True
        was_open = self.gate_open
        rate = self.fall_rate(self.tcfg.gate_window_s)
        self.gate_open = fall_gate_step(was_open, rate, self.tcfg.min_fall_fps, self.tcfg.resume_fall_fps)
        if was_open and not self.gate_open:
            log.info("Live analysis paused: fall lane at %.1f fps", rate)
        return self.gate_open

    def _gate(self) -> bool:
        """True if the lane may process now (fall priority and load shedding)."""
        if not self.quiet():
            self.paused, self.pause_reason = True, FALL_CHECK_REASON
            return False
        if not self._fall_gate():
            self.paused, self.pause_reason = True, FALL_GATE_REASON
            return False
        self.paused, self.pause_reason = False, ""
        if self.fall_fps is not None:
            f = self.fall_fps()
            if 0 < f < self.tcfg.min_fall_fps:
                self.backoff = min(8, self.backoff + 1)
            elif self.backoff > 1 and f >= self.tcfg.min_fall_fps * 1.25:
                self.backoff -= 1
        return self._submitted % self.backoff == 0

    def step(
        self, image: np.ndarray | None, t: float, frame_size: tuple[int, int] | None = None
    ) -> FrameContext | None:
        """Process one frame now (tests call this directly with explicit timestamps)."""
        with self._lock:
            if self.pipe is None:
                return None
            started = time.perf_counter()
            ctx = self.pipe.process_frame(image, self.frame_idx, t, frame_size)
            self.frame_idx += 1
            self.last_ctx = ctx
            self.started_t = t if self.started_t is None else self.started_t
            self.proc_times.append(time.perf_counter() - started)
            self.ts.append(t)
            for fb in ctx.feedback:
                self.messages.append({"t": round(t, 1), "text": fb.text, "category": fb.category})
                if self.say is not None and self.tcfg.speak and fb.category in SPOKEN and self.quiet():
                    self.say(fb.text)
            if ctx.task is not None and ctx.task.finished and self.finished_t is None:
                self.finished_t = t
            if self.on_objects is not None:
                seen = [(o.raw_label or o.label, o.conf, o.bbox) for o in ctx.objects if not o.ghost]
                self.on_objects(t, [x for x in seen if x[0] != "person"])
            return ctx

    def min_gap(self) -> float:
        """Shortest time between two lane frames: the nominal rate, stretched by the CPU cap
        (busy at most ``max_cpu_share`` of the time, from the measured processing time)."""
        gap = 1.0 / max(0.5, self.fps)
        share = self.tcfg.max_cpu_share
        if 0 < share < 1 and self.proc_times:
            gap = max(gap, (sum(self.proc_times) / len(self.proc_times)) / share)
        return gap

    def _loop(self) -> None:
        self.threads = limit_threads(self.tcfg.analysis_threads)  # this thread only: the fall lane keeps its own
        last = -1e9
        while not self._stop.is_set():
            with self._cond:
                if self._latest is None:
                    self._cond.wait(timeout=0.5)
                item, self._latest = self._latest, None
            if item is None:
                continue
            now = self.clock()
            if not self._gate() or now - last < self.min_gap():
                continue  # newest frame dropped: load shedding / fall priority
            last = now
            try:
                self.step(item[0], item[1])
            except Exception:  # a task-lane error must never affect fall monitoring
                log.exception("Task lane error")
                self._stop.wait(1.0)

    # ------------------------------------------------------------------ status
    def _machine(self):
        if self.pipe is None:
            return None
        return getattr(self.pipe.stages[-1], "machine", None)

    def status(self) -> dict[str, Any]:
        out: dict[str, Any] = {"running": self.running, "routine": self.routine, "routines": routine_titles(self.cfg)}
        if not self.running:
            return out
        machine = self._machine()
        ctx = self.last_ctx
        hand_object = None
        if ctx is not None:
            held = [i for i in ctx.interactions if i.relation in ("using", "holding")]
            near = [i for i in ctx.interactions if i.relation in ("touching", "near")]
            best = (held or near or [None])[0]
            if best is not None:
                hand_object = f"{best.relation} {best.object_label.replace('_', ' ')}"
        span = (self.ts[-1] - self.ts[0]) if len(self.ts) > 1 else 0.0
        fps = (len(self.ts) - 1) / span if span > 0 else 0.0
        slow = None
        if span >= 10 and not self.paused and fps < 0.6 * self.fps:
            what, late = ("The live analysis", "descriptions")
            if not self.analysing:
                what, late = ("The task assistant", "step messages")
            slow = (
                f"{what} runs slower than planned ({fps:.1f} of {self.fps:g} frames/s): "
                f"{late} may come late. Close other programs."
            )
        current = machine.current_step() if machine and not machine.status.finished else None
        task = machine.status.to_dict() if machine else None
        objects: list[str] = []
        if ctx is not None:  # names the detection supports (a guessed name only once confirmed)
            for o in ctx.objects:
                plain = o.confirmed_label is not None or not o.raw_label or o.raw_label == o.label
                name = ((o.confirmed_label or o.label) if plain else o.raw_label or o.label).replace("_", " ")
                if not o.ghost and name != "person" and name not in objects:
                    objects.append(name)
        out.update(
            {
                "mode": "analysis" if self.analysing else "routine",
                "title": machine.routine.title if machine else ("Live analysis" if self.analysing else self.routine),
                "objects": objects,
                "persons": len(ctx.persons) if ctx is not None else 0,
                "description": ctx.caption if ctx is not None else "",
                "task": task,
                "finished": bool(task and task.get("finished")),
                "next_instruction": None if current is None else f"Next: {current.instruction}.",
                "issues": task.get("issues", []) if task else [],
                "messages": list(self.messages)[-8:],
                "activity": ctx.activity.activity_label if ctx and ctx.activity else None,
                "hand_object": hand_object,
                "paused": self.paused,
                "pause_reason": self.pause_reason,
                "fps": round(fps, 1),
                "slow_warning": slow,
                "process_ms": round(1000 * sum(self.proc_times) / len(self.proc_times)) if self.proc_times else None,
                "backoff": self.backoff,
                "threads": self.threads,
                "nominal_fps": self.fps,
                "max_fps": round(1.0 / self.min_gap(), 1),  # after the CPU cap
                "frames": self.frame_idx,
            }
        )
        return out
