"""Records kept on this PC (requirement 11, decision Q9): labels and text only, local only.

* **Video analyses**: one JSON per analysis in ``<output.dir>/records/analyses/``: headline,
  summary, activities, objects, prompts and descriptions. Never the video or any image.
* **Live event log**: one JSON-lines file per day, ``events_YYYY-MM-DD.jsonl``, next to the
  behaviour layer's daily ``activity_YYYY-MM-DD.json`` (written only for a live camera).
* **Clean-up**: records older than ``records.keep_days`` are deleted. Only files whose *names*
  match the patterns below, directly inside these folders, are ever touched; anything else in
  the folders (or elsewhere) is left alone.
* **CSV export**: activities, observations and prompts from all three kinds of record.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import re
import threading
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

ANALYSIS_RE = re.compile(r"^analysis_(\d{4})(\d{2})(\d{2})-\d{6}_[0-9a-f]{6,32}\.json$")
EVENTS_RE = re.compile(r"^events_(\d{4})-(\d{2})-(\d{2})\.jsonl$")
ACTIVITY_RE = re.compile(r"^activity_(\d{4})-(\d{2})-(\d{2})\.json$")  # behaviour layer's daily records
CSV_FIELDS = ["date", "time", "source", "record", "type", "label", "text", "start_s", "end_s", "value"]
_lock = threading.Lock()


def _file_date(name: str, pattern: re.Pattern[str]) -> date | None:
    m = pattern.match(name)
    if not m:
        return None
    try:
        return date(int(m[1]), int(m[2]), int(m[3]))
    except ValueError:
        return None


def _safe_cell(v: Any) -> Any:
    """Spreadsheet-safe text: a cell starting with = + - @ would be run as a formula."""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@"):
        return "'" + v
    return v


class Records:
    """Analyses in ``analyses_dir``; live events and the daily activity files in ``live_dir``."""

    def __init__(self, analyses_dir: Path, live_dir: Path, keep_days: int = 30) -> None:
        self.analyses_dir = Path(analyses_dir)
        self.live_dir = Path(live_dir)
        self.keep_days = int(keep_days)
        self._cleaned: date | None = None

    # ------------------------------------------------------------------ analyses
    def save_analysis(self, data: dict[str, Any], source_name: str, kind: str, now: datetime | None = None) -> str:
        """Store one finished analysis; returns its record id."""
        now = now or datetime.now()
        rid = f"analysis_{now:%Y%m%d-%H%M%S}_{uuid.uuid4().hex[:8]}"
        record = analysis_record(data, rid, source_name, kind, now)
        self.analyses_dir.mkdir(parents=True, exist_ok=True)
        path = self.analyses_dir / f"{rid}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        self.cleanup()
        return rid

    def _analysis_files(self) -> list[Path]:
        if not self.analyses_dir.is_dir():
            return []
        return sorted(
            (p for p in self.analyses_dir.iterdir() if p.is_file() and ANALYSIS_RE.match(p.name)), reverse=True
        )

    def list_analyses(self) -> list[dict[str, Any]]:
        """Newest first: id, created, headline, source, kind, synthetic."""
        out = []
        for p in self._analysis_files():
            try:
                r = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                log.warning("Unreadable analysis record %s", p.name)
                continue
            out.append({k: r.get(k) for k in ("id", "created", "headline", "source", "kind", "synthetic")})
        return out

    def get_analysis(self, rid: str) -> dict[str, Any] | None:
        if not ANALYSIS_RE.match(f"{rid}.json"):
            return None  # only our own file names: no path tricks
        p = self.analyses_dir / f"{rid}.json"
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ live event log
    def events_path(self, day: str) -> Path:
        return self.live_dir / f"events_{day}.jsonl"

    def append_event(self, item: dict[str, Any], when: datetime | None = None) -> None:
        """One line per event; never raises (the fall monitor must not stop for a disk problem)."""
        when = when or datetime.now()
        if self._cleaned != when.date():  # a monitor can run for weeks: clean up once a day
            self._cleaned = when.date()
            try:
                self.cleanup(when.date())
            except OSError as exc:
                log.warning("Record clean-up failed: %s", exc)
        row = {"time": when.isoformat(timespec="seconds")}
        row.update({k: v for k, v in item.items() if isinstance(v, (str, int, float, bool)) or v is None})
        try:
            with _lock:
                self.live_dir.mkdir(parents=True, exist_ok=True)
                with open(self.events_path(f"{when:%Y-%m-%d}"), "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError as exc:
            log.warning("Could not write the live event log: %s", exc)

    def event_days(self) -> list[str]:
        if not self.live_dir.is_dir():
            return []
        return sorted((p.stem.removeprefix("events_") for p in self.live_dir.glob("events_*.jsonl")
                       if EVENTS_RE.match(p.name)), reverse=True)  # fmt: skip

    def events(self, day: str) -> list[dict[str, Any]]:
        p = self.events_path(day)
        if not EVENTS_RE.match(p.name) or not p.is_file():
            return []
        rows = []
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue  # a half-written last line after a power cut
        return rows

    # ------------------------------------------------------------------ retention
    def cleanup(self, today: date | None = None) -> list[str]:
        """Delete records older than ``keep_days`` (by the date in the file name). Returns the names
        deleted. ``keep_days`` <= 0 keeps everything."""
        if self.keep_days <= 0:
            return []
        cutoff = (today or date.today()) - timedelta(days=self.keep_days)
        deleted: list[str] = []
        for folder, patterns in ((self.analyses_dir, (ANALYSIS_RE,)), (self.live_dir, (EVENTS_RE, ACTIVITY_RE))):
            if not folder.is_dir():
                continue
            for p in folder.iterdir():
                if p.is_symlink() or not p.is_file():
                    continue
                d = next((d for pat in patterns if (d := _file_date(p.name, pat))), None)
                if d is not None and d < cutoff:
                    try:
                        p.unlink()
                        deleted.append(p.name)
                    except OSError as exc:
                        log.warning("Could not delete old record %s: %s", p.name, exc)
        if deleted:
            log.info("Deleted %d records older than %d days", len(deleted), self.keep_days)
        return deleted

    # ------------------------------------------------------------------ CSV export
    def export_csv(self) -> str:
        """Activities, observations and prompts from every kept record, oldest first."""
        rows: list[dict[str, Any]] = []
        for p in reversed(self._analysis_files()):
            try:
                rows += analysis_rows(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        rows += self._live_rows()
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: _safe_cell(r.get(k, "")) for k in CSV_FIELDS})
        return buf.getvalue()

    def _live_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        days = set(self.event_days())
        daily = sorted(p for p in self.live_dir.glob("activity_*.json") if ACTIVITY_RE.match(p.name)) \
            if self.live_dir.is_dir() else []  # fmt: skip
        for p in daily:
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            day = d.get("date", "")
            for label, secs in sorted((d.get("seconds") or {}).items()):
                rows.append({"date": day, "source": "live", "record": f"daily {day}", "type": "activity",
                             "label": label, "text": f"{label.replace('_', ' ')} (minutes that day)",
                             "value": round(float(secs) / 60, 1)})  # fmt: skip
            if day not in days:  # before the event log existed: the daily file's own prompt list
                for e in d.get("events") or []:
                    rows.append(_live_event_row(day, e))
        for day in sorted(days):
            rows += [_live_event_row(day, e) for e in self.events(day)]
        return rows


def open_records(cfg: Any) -> Records:
    """The records of this installation, from ``output.dir`` and the safety settings."""
    from hbu.safety.config import safety_config

    s = safety_config(cfg)
    return Records(cfg.path(cfg.output.dir) / "records" / "analyses", cfg.path(s.behaviour.records_dir),
                   s.records.keep_days)  # fmt: skip


def _live_event_row(day: str, e: dict[str, Any]) -> dict[str, Any]:
    t = str(e.get("time", ""))
    kind = str(e.get("kind", ""))
    return {
        "date": day,
        "time": t[11:19] if "T" in t else t,
        "source": "live",
        "record": f"events {day}",
        "type": "prompt" if kind == "prompt" else "observation",
        "label": kind,
        "text": e.get("text", ""),
    }


def analysis_record(data: dict[str, Any], rid: str, source_name: str, kind: str, now: datetime) -> dict[str, Any]:
    """The stored form of an analysis result: labels and text only."""
    meta = data.get("meta") or {}
    fps = float(meta.get("fps_processed") or 15.0)
    summary = data.get("video_summary") or {}
    events = data.get("activity_events") or []
    n = len([e for e in events if e.get("activity_label") not in ("idle", "unclear")])
    duration = (meta.get("frames") or 0) / fps
    headline = f"{source_name}: {duration:.0f} s, " + (f"{n} activit{'y' if n == 1 else 'ies'}" if n else "no activity")
    task = data.get("task")
    return {
        "id": rid,
        "created": now.isoformat(timespec="seconds"),
        "kind": kind,
        "source": source_name,
        "synthetic": bool(meta.get("synthetic_perception")),
        "routine": task.get("title") if task else None,
        "duration_s": round(duration, 1),
        "headline": headline,
        "summary": summary.get("text", ""),
        "activities": [
            {
                "label": e.get("activity_label"),
                "start_s": round(e.get("start_frame", 0) / fps, 1),
                "end_s": round((e.get("end_frame", 0) + 1) / fps, 1),
                "confidence": round(float(e.get("confidence", 0.0)), 2),
                "objects": list(e.get("objects") or []),
                "evidence": list(e.get("evidence") or []),
            }
            for e in events
        ],
        "objects": list(summary.get("objects") or []),
        "observations": [
            {"time_s": round(float(d.get("timestamp", 0.0)), 1), "text": d.get("text", "")}
            for d in data.get("descriptions") or []
            if d.get("text")
        ],
        "prompts": [
            {"time_s": round(float(f.get("timestamp", 0.0)), 1), "category": f.get("category", ""),
             "text": f.get("text", "")}
            for f in data.get("feedback") or []
        ],  # fmt: skip
        "task": _task_record(task),
    }


def _task_record(task: dict[str, Any] | None) -> dict[str, Any] | None:
    if not task:
        return None
    steps = [{"title": s.get("title"), "status": s.get("status")} for s in task.get("steps") or []]
    return {"title": task.get("title"), "steps": steps}


def analysis_rows(r: dict[str, Any]) -> list[dict[str, Any]]:
    created = str(r.get("created", ""))
    base = {"date": created[:10], "time": created[11:19], "source": "video analysis", "record": r.get("id", "")}
    label = f"{r.get('source', '')}{' (SYNTHETIC)' if r.get('synthetic') else ''}"
    rows = [{**base, "type": "observation", "label": "summary", "text": r.get("summary") or r.get("headline", "")}]
    rows += [
        {**base, "type": "activity", "label": a.get("label"), "text": label, "start_s": a.get("start_s"),
         "end_s": a.get("end_s"), "value": a.get("confidence")}
        for a in r.get("activities") or []
    ]  # fmt: skip
    rows += [{**base, "type": "observation", "label": "description", "text": o.get("text"), "start_s": o.get("time_s")}
             for o in r.get("observations") or []]  # fmt: skip
    rows += [{**base, "type": "prompt", "label": p.get("category"), "text": p.get("text"), "start_s": p.get("time_s")}
             for p in r.get("prompts") or []]  # fmt: skip
    return rows
