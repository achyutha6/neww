"""Fall-monitor evaluation: SYNTHETIC sample scenarios with ground-truth times, alarm
precision/recall and delay, false alarms on hard negatives, body-action accuracy, and
labelled real clips from ``data/labeled/falls/`` (reported separately as REAL).

Every scenario runs through the live monitor (fall state machine, gesture cancel, alarm,
alerts with mock sinks) with explicit timestamps: no waiting, no threads, no network.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hbu.config import Config
from hbu.pose.actions import (
    BODY_ACTIONS,
    SKELETON_LABELS,
    ActionSettings,
    BodyActionClassifier,
    frame_dataset,
    recognize_sequence,
)
from hbu.safety.config import SafetyCfg
from hbu.schemas import BBox, PersonState
from hbu.synthetic.skeleton import FALL_AT, SCENARIOS, SkeletonFrame, scenario


@dataclass(frozen=True)
class SampleSpec:
    scenario: str
    kind: str  # fall | negative
    expect_alarm: bool
    timer: str | None  # normal | urgent (possible injury indicator) | None
    expect_states: tuple[str, ...]
    description: str


SAMPLES: dict[str, SampleSpec] = {
    "fall_no_recovery": SampleSpec("fall_moving", "fall", True, "normal", ("CHECK_IN", "PRE_ALARM", "ALARM"),
                                   "falls, moves on the floor, never gets up: alarm at the configured time"),
    "fall_recover_10s": SampleSpec("fall_recover", "fall", False, None, ("RECOVERED",),
                                   "falls and is up again within about 10 s: no alarm"),
    "fall_recover_40s": SampleSpec("fall_recover_40", "fall", False, None, ("CHECK_IN", "PRE_ALARM", "RECOVERED"),
                                   "gets up after 40 s: check-in and pre-alarm warnings, no alarm"),
    "fall_wave_cancel": SampleSpec("fall_wave_cancel", "fall", False, None, ("CHECK_IN", "CANCELLED_BY_USER"),
                                   "falls, then waves both arms above the head: cancelled, no alarm"),
    "fall_no_movement": SampleSpec("fall_still", "fall", True, "urgent", ("ALARM",),
                                   "falls and lies motionless: earlier alarm (possible injury indicator)"),
    "fall_clutch_chest": SampleSpec("fall_clutch_chest", "fall", True, "urgent", ("ALARM",),
                                    "falls, hand held to the chest: earlier alarm (possible injury indicator)"),
    "fall_out_of_frame": SampleSpec("fall_leave", "fall", True, "urgent", ("PERSON_LOST", "ALARM"),
                                    "falls and crawls out of view: person lost, countdown continues, alarm"),
    "neg_sit_quick": SampleSpec("sit_quick", "negative", False, None, (), "sits down quickly on a chair"),
    "neg_bend_pick_up": SampleSpec("bend_pick_up", "negative", False, None, (), "bends to pick something up"),
    "neg_slow_lie_down": SampleSpec("lie_down", "negative", False, None, (), "lies down slowly on purpose"),
    "neg_quick_stumble": SampleSpec("stumble", "negative", False, None, (), "stumbles and recovers at once"),
    "neg_leave_upright": SampleSpec("leave_upright", "negative", False, None, (), "walks out of the room upright"),
}  # fmt: skip


def expected_alarm_t(spec: SampleSpec, scfg: SafetyCfg, fall_t: float = FALL_AT) -> float | None:
    """When the alarm is due by the configured timer (measured from the start of the fall)."""
    if not spec.expect_alarm:
        return None
    tl = scfg.fall.timeline
    return fall_t + tl.alarm_s * (scfg.fall.urgent_factor if spec.timer == "urgent" else 1.0)


# ---------------------------------------------------------------------- sample files
def make_sample(name: str, scfg: SafetyCfg, fps: float = 10.0, seed: int = 0) -> dict[str, Any]:
    spec = SAMPLES[name]
    frames = scenario(spec.scenario, fps, seed)
    return {
        "name": name,
        "SYNTHETIC": True,
        "description": spec.description,
        "scenario": spec.scenario,
        "fps": fps,
        "seed": seed,
        "kind": spec.kind,
        "ground_truth": {
            "fall_t": FALL_AT if spec.kind == "fall" else None,
            "expect_alarm": spec.expect_alarm,
            "timer": spec.timer,
            "expected_alarm_t": expected_alarm_t(spec, scfg),
            "expect_states": list(spec.expect_states),
            "note": "expected_alarm_t uses configs/safety.yaml at generation time",
        },
        "frames": [
            {
                "t": f.t,
                "label": f.label,
                "action": SKELETON_LABELS.get(f.label),
                "keypoints": None if f.keypoints is None else np.round(f.keypoints, 1).tolist(),
            }
            for f in frames
        ],
    }


def load_sample_frames(path: str | Path) -> tuple[dict[str, Any], list[SkeletonFrame]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    frames = [
        SkeletonFrame(f["t"], None if f["keypoints"] is None else np.asarray(f["keypoints"], float), f["label"])
        for f in data["frames"]
    ]
    return data, frames


# ---------------------------------------------------------------------- running
def _persons(f: SkeletonFrame) -> list[PersonState]:
    box: BBox | None = f.bbox
    return [] if f.keypoints is None or box is None else [PersonState(1, box, pose=f.keypoints)]


def run_frames(cfg: Config, scfg: SafetyCfg, frames: Iterable[SkeletonFrame]) -> dict[str, Any]:
    from hbu.alerts import MockPlayer, MockSink
    from hbu.live.monitor import LiveMonitor
    from hbu.pose.estimator import MockPoseEstimator

    sink = MockSink()
    scfg = scfg.updated({"actions": {"enabled": False}})  # alarms only (body actions are scored separately)
    m = LiveMonitor(cfg, scfg, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[sink], speak=lambda _: None)
    for f in frames:
        m.process(None, f.t, _persons(f))
    states = [e for e in m.log if e.get("state")]
    first: dict[str, float] = {}
    for e in states:
        first.setdefault(e["state"], e["t"])
    return {"first": first, "alarm_t": first.get("ALARM"), "alerts": sink.kinds(), "monitor": m}


def evaluate_samples(cfg: Config, scfg: SafetyCfg, seeds: list[int], fps_list: list[float]) -> dict[str, Any]:
    rows, tp, fp, fn, tn = [], 0, 0, 0, 0
    delays: list[float] = []
    for name, spec in SAMPLES.items():
        for fps in fps_list:
            for seed in seeds:
                r = run_frames(cfg, scfg, scenario(spec.scenario, fps, seed))
                alarm = r["alarm_t"] is not None
                tp += alarm and spec.expect_alarm
                fp += alarm and not spec.expect_alarm
                fn += (not alarm) and spec.expect_alarm
                tn += (not alarm) and not spec.expect_alarm
                exp = expected_alarm_t(spec, scfg)
                delay = round(r["alarm_t"] - exp, 2) if alarm and exp is not None else None
                if delay is not None:
                    delays.append(delay)
                states_ok = all(s in r["first"] for s in spec.expect_states)
                rows.append({
                    "sample": name, "fps": fps, "seed": seed, "alarm_t": r["alarm_t"], "expected_alarm_t": exp,
                    "delay_s": delay, "outcome_ok": alarm == spec.expect_alarm and states_ok,
                    "alerts": r["alerts"],
                })  # fmt: skip
    per_sample: dict[str, dict[str, Any]] = {}
    for name in SAMPLES:
        rs = [r for r in rows if r["sample"] == name]
        ds = [r["delay_s"] for r in rs if r["delay_s"] is not None]
        per_sample[name] = {
            "runs": len(rs),
            "correct": sum(r["outcome_ok"] for r in rs),
            "alarms": sum(r["alarm_t"] is not None for r in rs),
            "expected_alarm_t": rs[0]["expected_alarm_t"],
            "mean_alarm_t": round(float(np.mean([r["alarm_t"] for r in rs if r["alarm_t"] is not None])), 2)
            if any(r["alarm_t"] is not None for r in rs)
            else None,
            "mean_delay_s": round(float(np.mean(ds)), 2) if ds else None,
        }
    negatives = [r for r in rows if SAMPLES[r["sample"]].kind == "negative"]
    dup = sum(1 for r in rows if r["alerts"].count("alarm") > 1)
    return {
        "seeds": seeds,
        "fps": fps_list,
        "runs": len(rows),
        "precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "recall": round(tp / (tp + fn), 3) if tp + fn else None,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "delay_mean_s": round(float(np.mean(delays)), 2) if delays else None,
        "delay_max_s": round(float(np.max(delays)), 2) if delays else None,
        "hard_negative_runs": len(negatives),
        "hard_negative_false_alarms": sum(r["alarm_t"] is not None for r in negatives),
        "duplicate_escalations": dup,
        "per_sample": per_sample,
    }  # fmt: skip


# ---------------------------------------------------------------------- body actions
def body_dataset(seeds: Iterable[int], fps_list: Iterable[float]) -> tuple[list[list[float]], list[str]]:
    X, y = [], []
    for name in SCENARIOS:
        for fps in fps_list:
            for seed in seeds:
                xs, ys = frame_dataset(scenario(name, fps, seed))
                X += xs
                y += ys
    return X, y


def train_body_classifier(
    seeds: Iterable[int] = range(20), fps_list: Iterable[float] = (3, 10, 15)
) -> BodyActionClassifier:
    seeds, fps_list = list(seeds), list(fps_list)
    X, y = body_dataset(seeds, fps_list)
    return BodyActionClassifier.train(X, y, train_seeds=seeds, fps=fps_list)


def evaluate_body_actions(
    clf: BodyActionClassifier | None, seeds: list[int], fps_list: list[float], settings: ActionSettings | None = None
) -> dict[str, Any]:
    out: dict[str, Any] = {"seeds": seeds, "fps": fps_list, "modes": {}}
    truth: list[str] = []
    preds: dict[str, list[str]] = {}
    for name in SCENARIOS:
        for fps in fps_list:
            for seed in seeds:
                r = recognize_sequence(scenario(name, fps, seed), clf, settings)
                keep = [i for i, g in enumerate(r["truth"]) if g is not None]
                truth += [r["truth"][i] for i in keep]
                for mode, labels in r["pred"].items():
                    preds.setdefault(mode, []).extend(labels[i] for i in keep)
    for mode, pred in preds.items():
        per_class = {}
        for a in BODY_ACTIONS:
            idx = [i for i, t in enumerate(truth) if t == a]
            if idx:
                per_class[a] = {"support": len(idx), "recall": round(sum(pred[i] == a for i in idx) / len(idx), 3)}
        acc = sum(t == p for t, p in zip(truth, pred, strict=True)) / len(truth) if truth else 0.0
        out["modes"][mode] = {"frames": len(truth), "accuracy": round(acc, 3), "per_class": per_class}
        out["modes"][mode]["confusions"] = Counter(
            f"{t}->{p}" for t, p in zip(truth, pred, strict=True) if t != p
        ).most_common(3)
    return out


# ---------------------------------------------------------------------- labelled real clips
def evaluate_labeled(cfg: Config, scfg: SafetyCfg, folder: str | Path) -> dict[str, Any]:
    """Real clips: ``<clip>.mp4`` + ``<clip>.json`` ({"fall_t": s or null, "expect_alarm": bool}).
    Every frame is processed with the real pose model; after the clip ends its last frame is
    held (the clock keeps running) until the alarm is due."""
    import cv2

    from hbu.alerts import MockPlayer, MockSink
    from hbu.live.monitor import LiveMonitor

    folder = Path(folder)
    clips = (
        sorted(p for p in folder.glob("*") if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"})
        if folder.is_dir()
        else []
    )
    rows = []
    for clip in clips:
        label_path = clip.with_suffix(".json")
        if not label_path.is_file():
            rows.append({"clip": clip.name, "error": "no label file"})
            continue
        label = json.loads(label_path.read_text(encoding="utf-8"))
        m = LiveMonitor(cfg, scfg, player=MockPlayer(), sinks=[MockSink()], speak=lambda _: None)
        cap = cv2.VideoCapture(str(clip))
        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        i, t = 0, 0.0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            t = i / fps
            m.process(img, t)
            i += 1
        cap.release()
        horizon = max(t, (label.get("fall_t") or 0.0) + scfg.fall.timeline.alarm_s + 10.0)
        while t < horizon:
            t += 0.25
            m.idle(t, m.persons)
        first: dict[str, float] = {}
        for e in m.log:
            if e.get("state"):
                first.setdefault(e["state"], e["t"])
        alarm = "ALARM" in first
        rows.append({
            "clip": clip.name, "frames": i, "fall_t": label.get("fall_t"),
            "expect_alarm": bool(label.get("expect_alarm")),
            "alarm_t": first.get("ALARM"), "possible_fall_t": first.get("POSSIBLE_FALL"),
            "correct": alarm == bool(label.get("expect_alarm")),
        })  # fmt: skip
    return {"folder": str(folder), "clips": len(clips), "rows": rows}


# ---------------------------------------------------------------------- report
def falls_markdown(r: dict[str, Any]) -> list[str]:
    s, b = r["samples"], r["body_actions"]
    L = [
        "## H. Fall monitoring (SYNTHETIC skeletons)",
        "",
        f"{len(SAMPLES)} scenarios x seeds {s['seeds']} x {s['fps']} fps = {s['runs']} runs through the live monitor "
        "(fake clock). Positive = an alarm is expected.",
        "",
        "| alarm precision | alarm recall | TP | FP | FN | TN | mean delay vs timer | max delay | "
        "false alarms on hard negatives | duplicate escalations |",
        "|---|---|---|---|---|---|---|---|---|---|",
        f"| {s['precision']} | {s['recall']} | {s['tp']} | {s['fp']} | {s['fn']} | {s['tn']} | {s['delay_mean_s']} s | "
        f"{s['delay_max_s']} s | {s['hard_negative_false_alarms']}/{s['hard_negative_runs']} | "
        f"{s['duplicate_escalations']} |",
        "",
        "The scenarios are scripted: these scores show that the monitor follows its specification, not "
        "real-world accuracy (see the REAL clips below).",
        "",
        "Delay = alarm time - (fall start + configured timer; x urgent factor when a possible injury indicator "
        "is expected). It includes the time to detect the fall.",
        "",
        "| scenario | correct outcome | alarms | expected alarm (s) | mean alarm (s) | mean delay (s) |",
        "|---|---|---|---|---|---|",
    ]
    for name, d in s["per_sample"].items():
        L.append(
            f"| {name} | {d['correct']}/{d['runs']} | {d['alarms']} | {d['expected_alarm_t'] or '-'} | "
            f"{d['mean_alarm_t'] or '-'} | {d['mean_delay_s'] if d['mean_delay_s'] is not None else '-'} |"
        )
    L += ["", f"Body actions (per frame, held-out seeds {b['seeds']}, {b['fps']} fps):", "",
          "| mode | frames | accuracy |", "|---|---|---|"]  # fmt: skip
    for mode, d in b["modes"].items():
        L.append(f"| {mode} | {d['frames']} | {d['accuracy']} |")
    best = b["modes"].get("hybrid") or b["modes"]["rules"]
    L += [
        "",
        "Per class (hybrid): "
        + ", ".join(f"{a} {v['recall']} (n={v['support']})" for a, v in best["per_class"].items()),
    ]
    real = r.get("real", {})
    L += ["", "**REAL labelled clips** (`data/labeled/falls/`, see docs/FALL_RECORDING_GUIDE.md):", ""]
    if not real.get("rows"):
        L.append("No labelled real clips yet: no real-world fall numbers are reported.")
    else:
        L += ["| clip | frames | expect alarm | alarm (s) | correct |", "|---|---|---|---|---|"]
        for row in real["rows"]:
            if "error" in row:
                L.append(f"| {row['clip']} | - | - | - | {row['error']} |")
            else:
                L.append(
                    f"| {row['clip']} | {row['frames']} | {row['expect_alarm']} | {row['alarm_t']} | {row['correct']} |"
                )
    return L + [""]
