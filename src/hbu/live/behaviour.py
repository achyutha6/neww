"""Behaviour layer on the live monitor: context activities, time patterns, smart prompts, records.

The fall lane already recognises body actions (standing, sitting, walking, lying down, ...)
on every frame. This layer adds, at almost no cost:

* **Context activities.** A low-rate object scan (every ``scan_interval_s``, small input
  size, its own thread, newest frame only) finds a phone, a laptop / keyboard / mouse or a
  book. Near the main person's wrists or face they turn "sitting" or "standing" into
  ``using_phone``, ``working_at_computer`` or ``reading``.
* **Time patterns** in real time: how long the person has been sitting, working, on the
  phone, or visible without moving (prolonged inactivity, not a fall: the fall monitor
  handles the floor).
* **Smart prompts**: context-aware reminders (stand up and stretch, rest your eyes, put the
  phone down, "are you OK?") with the duration, the activity and the time of day in the
  sentence; repeated only after ``repeat_min``; never at night (``quiet_hours``), never during
  a routine, and never while a fall check, siren or test alarm is active.
* **Records**: minutes per activity per day and per hour, prompts and notes, as small JSON
  files (labels and durations only, never an image), plus a simple behaviour-change check:
  "less active than usual" compared with the person's own previous days.

Everything here is advisory. The fall alarm does not depend on it and is never delayed by it:
the scan pauses during any fall episode, the prompts use the task voice (played only while
no fall episode is active) and the inactivity note is shown on the dashboard only.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from hbu.safety.config import BehaviourCfg
from hbu.schemas import BBox, PersonState

log = logging.getLogger(__name__)

NOSE, L_WRIST, R_WRIST = 0, 9, 10
ACTIVE = ("walking", "standing", "bending", "waving")  # counted as "active" minutes
CONTEXT_OBJECTS = {  # COCO class -> context activity when near the hands (or the face, for a phone)
    "cell phone": "using_phone",
    "laptop": "working_at_computer",
    "keyboard": "working_at_computer",
    "mouse": "working_at_computer",
    "book": "reading",
}
TITLES = {
    "using_phone": "using a phone",
    "working_at_computer": "working at a computer",
    "reading": "reading",
    "lying_down": "lying down",
    "away": "not in view",
}


def title(label: str) -> str:
    return TITLES.get(label, label.replace("_", " "))


@dataclass
class SeenObject:
    label: str
    conf: float
    bbox: BBox
    t: float
    sure: bool = True  # False = "possibly": seen in only one recent scan (shown with "?", never spoken)


def _centre(b: BBox) -> tuple[float, float]:
    return ((b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2)


def _dist_to_box(p: tuple[float, float], b: BBox) -> float:
    dx = max(b.x1 - p[0], 0.0, p[0] - b.x2)
    dy = max(b.y1 - p[1], 0.0, p[1] - b.y2)
    return float(np.hypot(dx, dy))


def _point(kps: np.ndarray | None, i: int, min_conf: float = 0.3) -> tuple[float, float] | None:
    if kps is None or len(kps) <= i or kps[i][2] < min_conf:
        return None
    return float(kps[i][0]), float(kps[i][1])


def context_activity(person: PersonState, body: str | None, objects: list[SeenObject], cfg: BehaviourCfg) -> str | None:
    """The activity in context: a phone / computer / book near the hands while sitting or standing."""
    if body not in ("sitting", "standing"):
        return body
    h = max(1.0, person.bbox.y2 - person.bbox.y1)
    hands = [p for p in (_point(person.pose, L_WRIST), _point(person.pose, R_WRIST)) if p is not None]
    face = _point(person.pose, NOSE)
    best: tuple[float, str] | None = None
    for o in objects:
        act = CONTEXT_OBJECTS.get(o.label)
        if act is None:
            continue
        points = hands + ([face] if act == "using_phone" and face is not None else [])
        if not points:
            continue
        d = min(_dist_to_box(p, o.bbox) for p in points) / h  # in body heights
        if d <= cfg.near_hand and (best is None or d < best[0]):
            best = (d, act)
    return best[1] if best else body


class MotionMeter:
    """Fastest keypoint movement over ``window_s`` (body heights per second); robust to frame rate."""

    def __init__(self, window_s: float = 2.0) -> None:
        self.window_s = window_s
        self.samples: deque[tuple[float, np.ndarray, float]] = deque()

    def update(self, t: float, person: PersonState) -> float | None:
        if person.pose is None:
            return None
        h = max(1.0, person.bbox.y2 - person.bbox.y1)
        self.samples.append((t, np.asarray(person.pose, dtype=float), h))
        while len(self.samples) > 2 and t - self.samples[1][0] >= self.window_s:
            self.samples.popleft()
        t0 = self.samples[0][0]
        if t - t0 < 0.5 * self.window_s:
            return None
        k1 = self.samples[-1][1]
        # the largest displacement from the newest pose to ANY pose in the window: back-and-forth
        # movement (typing, stirring, rocking) counts, even if it returns to the same place
        best = None
        for _, k0, _ in list(self.samples)[:-1]:
            ok = (k0[:, 2] >= 0.3) & (k1[:, 2] >= 0.3)
            if ok.any():
                d = float(np.hypot(*(k1[ok, :2] - k0[ok, :2]).T).max())
                best = d if best is None else max(best, d)
        return None if best is None else best / h / (t - t0)


@dataclass
class Episode:
    """A continuous stretch of one behaviour; short interruptions (``gap_s``) are tolerated."""

    since: float | None = None
    last: float | None = None
    prompts: int = 0
    next_prompt_s: float = 0.0

    def update(self, t: float, active: bool, gap_s: float) -> None:
        if active:
            if self.since is None or self.last is None or t - self.last > gap_s:
                self.since, self.prompts, self.next_prompt_s = t, 0, 0.0
            self.last = t
        elif self.last is not None and t - self.last > gap_s:
            self.since = self.last = None

    def minutes(self, t: float) -> float:
        return 0.0 if self.since is None else (t - self.since) / 60.0


# ---------------------------------------------------------------------- smart prompts
def part_of_day(hour: int) -> str:
    return "this morning" if hour < 12 else "this afternoon" if hour < 18 else "this evening"


def prompt_text(kind: str, minutes: float, n: int, hour: int) -> str:
    """Context-aware wording: duration, activity, time of day; the n-th repeat is phrased differently."""
    m = int(round(minutes))
    late = hour >= 21
    if kind == "sitting":
        return [
            f"You have been sitting for {m} minutes. Time to stand up and stretch your legs.",
            f"Still sitting after {m} minutes. A short walk is good for your back and circulation.",
        ][n % 2]
    if kind == "working":
        if late:
            return f"You have been at the computer for {m} minutes and it is getting late. Time to rest your eyes."
        return [
            f"You have been working at the computer for {m} minutes. Take a five-minute break and rest your eyes.",
            f"{m} minutes at the computer. Look into the distance for a moment and have a glass of water.",
        ][n % 2]
    if kind == "phone":
        return [
            f"You have been on your phone for {m} minutes. How about a short break?",
            f"{m} minutes on the phone. Put it down for a moment and stretch your neck and shoulders.",
        ][n % 2]
    if kind == "inactivity":
        return f"Are you OK? You have not moved for {m} minutes. Please move or wave if you are fine."
    raise ValueError(kind)


@dataclass
class DayRecord:
    date: str
    seconds: dict[str, float] = field(default_factory=dict)  # activity -> seconds
    active_by_hour: list[float] = field(default_factory=lambda: [0.0] * 24)  # active seconds per hour
    seen_by_hour: list[float] = field(default_factory=lambda: [0.0] * 24)  # monitored seconds per hour
    events: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "date": self.date,
            "seconds": {k: round(v, 1) for k, v in sorted(self.seconds.items())},
            "active_by_hour": [round(v, 1) for v in self.active_by_hour],
            "seen_by_hour": [round(v, 1) for v in self.seen_by_hour],
            "events": self.events[-200:],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DayRecord:
        return cls(
            d["date"],
            dict(d.get("seconds", {})),
            list(d.get("active_by_hour", [0.0] * 24)),
            list(d.get("seen_by_hour", [0.0] * 24)),
            list(d.get("events", [])),
        )


class RecordStore:
    """One small JSON file per day: ``activity_YYYY-MM-DD.json`` (labels and durations only)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def path(self, date: str) -> Path:
        return self.root / f"activity_{date}.json"

    def load(self, date: str) -> DayRecord:
        p = self.path(date)
        if p.is_file():
            try:
                return DayRecord.from_dict(json.loads(p.read_text(encoding="utf-8")))
            except (ValueError, KeyError):
                log.warning("Unreadable activity record %s: starting a new one", p.name)
        return DayRecord(date)

    def save(self, rec: DayRecord) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.path(rec.date).with_suffix(".tmp")
        tmp.write_text(json.dumps(rec.to_dict(), indent=1), encoding="utf-8")
        tmp.replace(self.path(rec.date))

    def dates(self) -> list[str]:
        return sorted(p.stem.removeprefix("activity_") for p in self.root.glob("activity_*.json"))

    def history(self, days: int = 7, before: str | None = None) -> list[DayRecord]:
        ds = [d for d in self.dates() if before is None or d < before]
        return [self.load(d) for d in ds[-days:]]


def compare_with_usual(today: DayRecord, previous: list[DayRecord], hour: int, cfg: BehaviourCfg) -> str | None:
    """'Less active than usual' note: today's active minutes up to ``hour`` against the mean of the
    person's previous days over the same hours (only days and hours that were really monitored)."""
    seen_today = sum(today.seen_by_hour[:hour])
    if seen_today < 3600 * cfg.min_monitored_h:
        return None
    usable = [d for d in previous if sum(d.seen_by_hour[:hour]) >= 0.6 * seen_today]
    if len(usable) < cfg.min_baseline_days:
        return None
    # rates per monitored hour, so a camera that was off for a while does not look like inactivity
    rate_today = sum(today.active_by_hour[:hour]) / seen_today
    usual = float(np.mean([sum(d.active_by_hour[:hour]) / sum(d.seen_by_hour[:hour]) for d in usable]))
    if usual > 0 and rate_today < cfg.low_activity_ratio * usual:
        return (
            f"Less active than usual today: active {100 * rate_today:.0f}% of the monitored time until "
            f"{hour:02d}:00, usually {100 * usual:.0f}% ({len(usable)} previous days). An observation, not a diagnosis."
        )
    return None


# ---------------------------------------------------------------------- object scan
class ObjectScanner:
    """Low-rate object detection for the behaviour layer (its own thread, newest frame only)."""

    def __init__(
        self,
        cfg: Any,
        bcfg: BehaviourCfg,
        allowed: Callable[[], bool],
        on_result: Callable[[float, list[SeenObject]], None],
        detect: Callable[[np.ndarray], list[SeenObject]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        threads: int = 0,
        open_vocab: bool = False,
        scene: bool = False,
    ) -> None:
        self.cfg, self.bcfg = cfg, bcfg
        self.open_vocab = open_vocab  # YOLO-World with detector.open_vocab.classes (Step 10), at its own rate
        self.scene = scene  # slow scene scan: the larger detector for the room (books, shelves, chairs, bags)
        self.interval_s = (bcfg.open_vocab_interval_s if open_vocab else
                           bcfg.scene_scan_interval_s if scene else bcfg.scan_interval_s)  # fmt: skip
        self.allowed, self.on_result = allowed, on_result
        self.threads = threads  # CPU threads of the scan's detector (0 = no limit); the fall lane keeps its own
        self._detect = detect
        self.clock = clock
        self._model = None
        self._latest: tuple[np.ndarray, float] | None = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_scan: float | None = None
        self.scan_ms: deque[float] = deque(maxlen=20)
        self.error: str | None = None

    def detect(self, image: np.ndarray) -> list[SeenObject]:
        if self._detect is not None:
            return self._detect(image)
        if self.open_vocab:  # YOLOE prompt-free (bundled) or YOLO-World: hbu.perception.open_vocab
            if self._model is None:
                from hbu.perception.open_vocab import OpenVocabDetector

                self._model = OpenVocabDetector(self.cfg, self.bcfg.open_vocab_imgsz, self.bcfg.open_vocab_conf)
            return self._model.detect(image)
        if self._model is None:
            from ultralytics import YOLO

            from hbu.perception.detector_tracker import _ensure_weights

            name = self.cfg.detector.offline_model if self.scene else self.cfg.detector.model
            self._model = YOLO(_ensure_weights(name, self.cfg.path(self.cfg.detector.weights_dir)))
            from hbu.perception.detector_tracker import class_ids

            names = {n.lower(): i for i, n in self._model.names.items()}
            self._classes = [names[c] for c in self.bcfg.scan_classes if c in names]
            if self.bcfg.scan_all_classes or self.scene:  # addition A: every visible object (persons: the pose)
                self._classes = class_ids(self._model.names, self.cfg.detector.model_copy(update={"all_classes": True}),
                                          ("person",))  # fmt: skip
        from hbu.utils.device import resolve_device

        r = self._model.predict(
            image,
            imgsz=self.bcfg.scene_scan_imgsz if self.scene else self.bcfg.scan_imgsz,
            conf=self.bcfg.scene_scan_conf if self.scene else self.bcfg.scan_conf,
            classes=self._classes,
            device=resolve_device(self.cfg.perception.device),
            verbose=False,
        )[0]
        out: list[SeenObject] = []
        strict = {k.lower(): v for k, v in self.cfg.detector.class_min_conf.items()}
        if r.boxes is not None:
            boxes = r.boxes
            for b, c, p in zip(
                boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy(), strict=True
            ):
                label = str(r.names[int(c)]).lower()
                if p >= strict.get(label, 0.0):  # often-confused labels (scissors, remote...) need more confidence
                    out.append(SeenObject(label, float(p), BBox(*map(float, b)), 0.0))
        return out

    def submit(self, image: np.ndarray | None, t: float) -> None:
        if image is None or self._thread is None:
            return
        with self._cond:
            self._latest = (image, t)
            self._cond.notify()

    def scan_once(self, image: np.ndarray, t: float) -> list[SeenObject]:
        started = time.perf_counter()
        objs = self.detect(image)
        self.scan_ms.append(1000 * (time.perf_counter() - started))
        for o in objs:
            o.t = t
        self.last_scan = self.clock()
        self.on_result(t, objs)
        return objs

    def start(self) -> None:
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="behaviour-scan", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=10)
        self._thread = None

    def _loop(self) -> None:
        from hbu.live.task_lane import limit_threads

        limit_threads(self.threads)  # this thread only
        while not self._stop.is_set():
            with self._cond:
                if self._latest is None:
                    self._cond.wait(timeout=0.5)
                item, self._latest = self._latest, None
            if item is None:
                continue
            due = self.last_scan is None or self.clock() - self.last_scan >= self.interval_s
            if not due or not self.allowed():
                continue
            try:
                self.scan_once(*item)
                self.error = None
            except Exception as exc:  # the scan is optional: it must never affect fall monitoring
                what = "open-vocabulary scan (YOLO-World)" if self.open_vocab else "object scan"
                self.error = f"{what} unavailable: {type(exc).__name__}"
                log.exception("Behaviour object scan failed")
                self._stop.wait(30.0)


# ---------------------------------------------------------------------- the layer
class BehaviourMonitor:
    def __init__(
        self,
        bcfg: BehaviourCfg,
        records_dir: Path,
        quiet: Callable[[], bool] = lambda: True,
        busy: Callable[[], bool] = lambda: False,
        say: Callable[[str], None] | None = None,
        wall: Callable[[], float] = time.time,
        persist: bool = False,
    ) -> None:
        self.cfg = bcfg
        self.store = RecordStore(records_dir)
        self.persist = persist  # records are written only for a live camera (never tests, samples, eval)
        self.quiet, self.busy = quiet, busy  # no fall episode / no routine running
        self.say = say
        self.wall = wall
        self._lock = threading.RLock()
        self.objects: list[SeenObject] = []
        self.motion = MotionMeter(bcfg.motion_window_s)
        self.sitting, self.working, self.phone = Episode(), Episode(), Episode()
        self.inactive = Episode()
        self.inactivity_prompt_t: float | None = None
        self.inactivity_notified = False
        self.current: str | None = None
        self.body: str | None = None
        self.speed: float | None = None
        self.last_t: float | None = None
        self.prompts: deque[dict[str, Any]] = deque(maxlen=20)
        self.notes: deque[dict[str, Any]] = deque(maxlen=20)
        self.record = self.store.load(self._date()) if persist else DayRecord(self._date())
        self.main_id: int | None = None
        self.last_save = -1e9
        self.last_compare_hour = -1

    # -------------------------------------------------------------- helpers
    def _now_dt(self) -> datetime:
        return datetime.fromtimestamp(self.wall())

    def _date(self) -> str:
        return self._now_dt().strftime("%Y-%m-%d")

    def quiet_hours(self) -> bool:
        a, b = (int(x.split(":")[0]) * 60 + int(x.split(":")[1]) for x in self.cfg.quiet_hours)
        dt = self._now_dt()
        m = dt.hour * 60 + dt.minute
        return (a <= m < b) if a <= b else (m >= a or m < b)

    def on_objects(self, t: float, objs: list[SeenObject]) -> None:
        with self._lock:
            self.objects = [o for o in self.objects if t - o.t <= self.cfg.object_memory_s] + objs

    def _event(self, kind: str, text: str, t: float, **extra: Any) -> dict[str, Any]:
        item = {"time": self._now_dt().strftime("%H:%M:%S"), "t": round(t, 1), "kind": kind, "text": text, **extra}
        self.record.events.append(item)
        return item

    # -------------------------------------------------------------- per frame (cheap, fall lane)
    def update(self, t: float, persons: list[PersonState], actions: dict[int, str]) -> str | None:
        with self._lock:
            dt = 0.0 if self.last_t is None else min(max(t - self.last_t, 0.0), self.cfg.max_gap_s)
            self.last_t = t
            date = self._date()
            if date != self.record.date:  # midnight: close the day
                self._save()
                self.record = self.store.load(date) if self.persist else DayRecord(date)
            self.objects = [o for o in self.objects if t - o.t <= self.cfg.object_memory_s]
            posed = [p for p in persons if p.pose is not None]
            main = max(posed, key=lambda p: p.bbox.area, default=None) if posed else None
            self.main_id = None if main is None else main.track_id
            if main is None:
                self.body = None
                self.current = "away"
                self.speed = None
                self.motion = MotionMeter(self.cfg.motion_window_s)
            else:
                self.body = actions.get(main.track_id)
                self.current = context_activity(main, self.body, self.objects, self.cfg) or "unknown"
                self.speed = self.motion.update(t, main)
            self._account(dt)
            self._patterns(t, main is not None)
            if t - self.last_save >= self.cfg.save_every_s:
                self.last_save = t
                self._save()
            return self.current

    def set_persist(self, on: bool) -> None:
        """Live camera: keep daily records on disk (continuing today's file)."""
        with self._lock:
            if on and not self.persist:
                self.record = self.store.load(self._date())
            self.persist = on

    def _save(self) -> None:
        if self.persist:
            self.store.save(self.record)

    def _account(self, dt: float) -> None:
        if dt <= 0 or self.current is None:
            return
        rec, hour = self.record, self._now_dt().hour
        rec.seconds[self.current] = rec.seconds.get(self.current, 0.0) + dt
        if self.current != "away":
            rec.seen_by_hour[hour] += dt
            if self.current in ACTIVE:
                rec.active_by_hour[hour] += dt

    def _patterns(self, t: float, visible: bool) -> None:
        c = self.cfg
        seated = self.body == "sitting"
        self.sitting.update(t, seated, c.break_reset_s)
        self.working.update(t, self.current == "working_at_computer", c.context_gap_s)
        self.phone.update(t, self.current == "using_phone", c.context_gap_s)
        still = visible and self.speed is not None and self.speed < c.still_speed
        moved = visible and self.speed is not None and self.speed >= c.still_speed
        if moved:
            if self.inactivity_prompt_t is not None:
                self._note(t, "inactivity_resolved", "Movement seen again after the inactivity check.")
            self.inactive.update(t, False, 0.0)
            self.inactivity_prompt_t, self.inactivity_notified = None, False
        elif still:
            self.inactive.update(t, True, c.max_gap_s)
        elif not visible:
            self.inactive = Episode()
            self.inactivity_prompt_t, self.inactivity_notified = None, False
        if not self.quiet():
            return  # a fall check, siren or test alarm owns the voice and the person's attention
        hour = self._now_dt().hour
        night = self.quiet_hours()
        if not night and not self.busy():
            for kind, ep, limit in (
                ("working", self.working, c.work_break_min),
                ("phone", self.phone, c.phone_break_min),
                ("sitting", self.sitting, c.sit_break_min),
            ):
                if limit > 0 and ep.since is not None and ep.minutes(t) >= limit + ep.next_prompt_s / 60:
                    self._prompt(kind, prompt_text(kind, ep.minutes(t), ep.prompts, hour), t, ep.minutes(t))
                    ep.prompts += 1
                    ep.next_prompt_s = (ep.minutes(t) - limit) * 60 + c.repeat_min * 60
                    break  # one reminder at a time
        self._inactivity(t, night)
        if hour != self.last_compare_hour and hour >= c.compare_from_hour:
            self.last_compare_hour = hour
            already = any(e["kind"] == "less_active" for e in self.record.events)
            previous = self.store.history(c.baseline_days, self.record.date) if self.persist else []
            note = None if already else compare_with_usual(self.record, previous, hour, c)
            if note:
                self._note(t, "less_active", note)

    def _inactivity(self, t: float, night: bool) -> None:
        c = self.cfg
        if c.inactivity_min <= 0 or self.inactive.since is None or (night and not c.inactivity_at_night):
            return
        m = self.inactive.minutes(t)
        if self.inactivity_prompt_t is None and m >= c.inactivity_min:
            self.inactivity_prompt_t = t
            self._prompt("inactivity", prompt_text("inactivity", m, 0, self._now_dt().hour), t, m)
        elif (
            self.inactivity_prompt_t is not None
            and not self.inactivity_notified
            and t - self.inactivity_prompt_t >= c.inactivity_response_s
        ):
            self.inactivity_notified = True
            text = f"No movement for {m:.0f} minutes, also after the spoken check (not on the floor)."
            self._note(t, "inactivity_concern", text)

    def _prompt(self, kind: str, text: str, t: float, minutes: float) -> None:
        item = self._event("prompt", text, t, prompt=kind, minutes=round(minutes, 1))
        self.prompts.append(item)
        log.info("Behaviour prompt (%s): %s", kind, text)
        if self.say is not None:  # the monitor logs it and speaks it (if behaviour.speak)
            self.say(text)

    def _note(self, t: float, kind: str, text: str) -> None:
        self.notes.append(self._event(kind, text, t))

    # -------------------------------------------------------------- read side
    def status(self) -> dict[str, Any]:
        with self._lock:
            t = self.last_t or 0.0
            secs = self.record.seconds
            top = sorted(((k, v) for k, v in secs.items() if k != "away"), key=lambda kv: -kv[1])[:6]
            return {
                "activity": self.current,
                "activity_title": title(self.current) if self.current else None,
                "body": self.body,
                "moving": None if self.speed is None else self.speed >= self.cfg.still_speed,
                "sitting_min": round(self.sitting.minutes(t), 1),
                "working_min": round(self.working.minutes(t), 1),
                "phone_min": round(self.phone.minutes(t), 1),
                "still_min": round(self.inactive.minutes(t), 1),
                "objects": sorted({o.label for o in self.objects}),
                "prompts": list(self.prompts)[-5:],
                "notes": list(self.notes)[-5:],
                "today": {
                    "date": self.record.date,
                    "minutes": {k: round(v / 60, 1) for k, v in top},
                    "active_min": round(sum(self.record.active_by_hour) / 60, 1),
                    "monitored_min": round(sum(self.record.seen_by_hour) / 60, 1),
                },
                "quiet_hours": self.quiet_hours(),
            }

    def history(self, days: int = 7) -> list[dict[str, Any]]:
        with self._lock:
            if not self.persist:
                return [self.record.to_dict()]
            self._save()
            return [r.to_dict() for r in self.store.history(days)]

    def close(self) -> None:
        with self._lock:
            self._save()
