"""Re-runnable evaluation. Every number in docs/EVALUATION.md comes from this script.

    python scripts/evaluate.py                 # full run (writes outputs/eval/)
    python scripts/evaluate.py --quick         # fewer test sessions

Experiments
  A. Activity recognition on held-out synthetic tea sessions: rules / classifier / hybrid
     (per-frame accuracy, macro-F1, per-class P/R, confusion matrix), reported per variant.
  B. VLM ablation: hybrid + VLM with the static vs the adaptive prompt (VLM-answer accuracy at
     trigger frames, call count, prompt size, latency). Accuracy needs a real backend; with the
     offline mock only call counts and prompt sizes are reported.
  C. Efficiency: FPS and per-stage latency; VLM calls per minute with event triggers vs a fixed
     1 call / s baseline; real-model perception latency when weights are available.
  D. Tea task tracking: step detection rate and delay, false completions, detection of skipped
     and out-of-order steps, on all variants.
  E. Feedback appropriateness on a hand-annotated expected-feedback timeline
     (data/annotations/tea_feedback_expected.yaml), plus repeat counts.
  F. Real clips from data/labeled/make_tea/ (picked up automatically; none -> reported as none).
  G. Take-medicine routine, reported separately: activity recognition, step detection, the
     forgotten-pill and double-dose alerts, false alerts, and the canonical feedback timelines.

All synthetic results use the tea / medicine scene simulator with simulated perception and are
labelled SYNTHETIC in every table.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score  # noqa: E402

from hbu.activity.classifier import ActivityClassifier  # noqa: E402
from hbu.activity.temporal import frame_labels  # noqa: E402
from hbu.config import Config, load_config, load_yaml  # noqa: E402
from hbu.factory import build_stages  # noqa: E402
from hbu.perception.vocabulary import ObjectVocabulary  # noqa: E402
from hbu.pipeline import Pipeline  # noqa: E402
from hbu.safety.config import safety_config  # noqa: E402
from hbu.safety.fall_eval import (  # noqa: E402
    BodyActionClassifier,
    evaluate_body_actions,
    evaluate_labeled,
    evaluate_samples,
    falls_markdown,
    train_body_classifier,
)
from hbu.synthetic import (  # noqa: E402
    BRUSH_VARIANTS,
    MEDICINE_VARIANTS,
    VARIANTS,
    generate_medicine_scenario,
    generate_scenario,
    generate_tea_scenario,
    scenario_task,
    split_sample,
)
from hbu.synthetic.medicine_scenario import MEDICINE_TASK  # noqa: E402
from hbu.synthetic.renderer import render_frame  # noqa: E402
from hbu.synthetic.tea_scenario import Scenario  # noqa: E402
from hbu.utils.logging import setup_logging, write_json  # noqa: E402
from hbu.viz import bar_figure, confusion_figure, latency_figure, timeline_figure  # noqa: E402

TEST_SEED_OFFSET = 1000
MODES = ("rules", "classifier", "hybrid")


# ---------------------------------------------------------------------- helpers
def offline_cfg(cfg: Config, **extra: Any) -> Config:
    # The tea experiments are defined with the tea routine; since C1 the app default is no routine,
    # so name it here (callers override it with their own routine, or '' for none).
    base = {
        "vlm": {"async_mode": False},
        "assist": {"modalities": {"audio": False}, "active_task": "make_tea"},
        "output": {"save_audio": False},
    }
    for k, v in extra.items():
        base.setdefault(k, {}).update(v)
    return cfg.updated(base)


def run_session(
    cfg: Config,
    sc: Scenario,
    mode: str = "hybrid",
    use_vlm: bool = False,
    render: bool = False,
    run_dir: Path | None = None,
    classifier: ActivityClassifier | None = None,
    chain: Any = None,
) -> dict[str, Any]:
    """Run the pipeline (without video I/O) on a simulated session; returns finalize() data + GT."""
    stages = build_stages(cfg, scenario=sc, activity_mode=mode, use_vlm=use_vlm, classifier=classifier, vlm_chain=chain)
    pipe = Pipeline(cfg, stages)
    pipe.start(None, run_dir)
    feedback_frames: list[int] = []
    try:
        for f in sc.frames:
            frame = render_frame(f, sc.width, sc.height) if render else None
            ctx = pipe.process_frame(frame, f.frame_idx, f.timestamp, (sc.width, sc.height))
            feedback_frames += [fb.frame_idx for fb in ctx.feedback]
        out = pipe.finish()
    finally:
        pipe.close()
    out["timing"] = pipe.timer.report()
    out["n_frames"] = len(sc.frames)
    out["gt_labels"] = sc.activity_labels
    out["pred_labels"] = frame_labels(_events(out), len(sc.frames))
    return out


def _events(out: dict[str, Any]) -> list:
    from hbu.schemas import ActivityEvent

    return [
        ActivityEvent(
            **{
                k: e[k]
                for k in (
                    "activity_label",
                    "confidence",
                    "start_frame",
                    "end_frame",
                    "participants",
                    "evidence",
                    "source",
                    "objects",
                )
            }
        )
        for e in out.get("activity_events", [])
    ]


def present_labels(y_true: list[str], y_pred: list[str], labels: list[str]) -> list[str]:
    """Labels that occur in this data (ground truth or prediction).

    A label that occurs in neither (e.g. taking_pill in tea sessions) would add an
    undefined F1 of 0 to the macro average without any data behind it.
    """
    seen = set(y_true) | set(y_pred)
    return [lbl for lbl in labels if lbl in seen]


UNCLEAR = "unclear"  # predicted "cannot tell" (requirement 8); never a ground-truth activity


def metrics(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, Any]:
    """Per-frame metrics. An "unclear" frame counts as wrong in accuracy and F1 (strict) and is
    reported on its own: unclear_rate, and accuracy over the frames that were decided."""
    labels = present_labels(y_true, y_pred, labels)
    decided = [(t, p) for t, p in zip(y_true, y_pred, strict=True) if p != UNCLEAR]
    return {
        "frames": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "unclear_rate": round((len(y_true) - len(decided)) / len(y_true), 4) if y_true else 0.0,
        "accuracy_decided": round(sum(t == p for t, p in decided) / len(decided), 4) if decided else None,
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "per_class": {
            k: {m: round(v, 4) for m, v in d.items()}
            for k, d in classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0).items()
            if k in labels
        },
    }


def ensure_classifier(cfg: Config, vocab: ObjectVocabulary, train_seeds: int) -> ActivityClassifier:
    from hbu.activity.features import FeatureExtractor

    names = FeatureExtractor(cfg, vocab).feature_names
    clf = ActivityClassifier.load(cfg.path(cfg.activity.classifier_path), names)
    if clf is not None:
        return clf
    print("No trained classifier found: building the synthetic dataset and training it now ...")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_dataset
    import train_classifier

    build_dataset.build(train_seeds, 6, include_real=True, out_dir=cfg.path("data/datasets"))
    train_classifier.train(cfg.path("data/datasets"), cfg.path("outputs/classifier"))
    clf = ActivityClassifier.load(cfg.path(cfg.activity.classifier_path), names)
    assert clf is not None
    return clf


# ---------------------------------------------------------------------- experiments
def exp_activity(
    cfg: Config, clf: ActivityClassifier, labels: list[str], seeds: list[int], out_dir: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    res: dict[str, Any] = {
        "data": "SYNTHETIC (simulated tea sessions, simulated perception)",
        "test_seeds": seeds,
        "variants": list(VARIANTS),
        "modes": {},
    }
    sessions: dict[str, Any] = {}
    # (row name, fusion mode, centre alignment); the last row isolates the alignment effect
    runs = [(m, m, True) for m in MODES] + [("hybrid, no centre alignment", "hybrid", False)]
    for name, mode, align in runs:
        y_t: list[str] = []
        y_p: list[str] = []
        per_variant: dict[str, tuple[list[str], list[str]]] = {}
        for v in VARIANTS:
            for s in seeds:
                sc = generate_tea_scenario(v, seed=s, fps=cfg.video.fps_target, randomize=True)
                c = offline_cfg(
                    cfg,
                    perception={"synthetic_noise": {"seed": s}},
                    assist={"active_task": ""},
                    activity={"center_align": align},
                )
                out = run_session(c, sc, mode, classifier=clf)
                y_t += out["gt_labels"]
                y_p += out["pred_labels"]
                pv = per_variant.setdefault(v, ([], []))
                pv[0].extend(out["gt_labels"])
                pv[1].extend(out["pred_labels"])
                if name == "hybrid" and v == "normal" and s == seeds[0]:
                    sessions["example"] = (sc, out)
        m = metrics(y_t, y_p, labels)
        m["by_variant"] = {
            v: {k: val for k, val in metrics(a, b, labels).items() if k != "per_class"}
            for v, (a, b) in per_variant.items()
        }
        m["labels"] = present_labels(y_t, y_p, labels) + ([UNCLEAR] if UNCLEAR in y_p else [])
        m["confusion_matrix"] = confusion_matrix(y_t, y_p, labels=m["labels"]).tolist()
        res["modes"][name] = m
    confusion_figure(
        np.array(res["modes"]["hybrid"]["confusion_matrix"]),
        res["modes"]["hybrid"]["labels"],
        "Activity recognition, hybrid (SYNTHETIC tea sessions, per frame)",
        out_dir / "confusion_hybrid.png",
    )
    return res, sessions


def exp_vlm(cfg: Config, labels: list[str], clf: ActivityClassifier, out_dir: Path, seed: int) -> dict[str, Any]:
    from hbu.vlm.backends import build_backends

    chain = build_backends(cfg.vlm.backends, cfg.vlm.anthropic, cfg.vlm.local_hf, "cpu", str(cfg.path("models/hf")))
    real = [n for n in chain.active_names() if n != "mock"]
    res: dict[str, Any] = {
        "backends_available": chain.active_names(),
        "real_backend": real[0] if real else None,
        "data": "SYNTHETIC rendered tea sessions",
        "modes": {},
    }
    variants = ("normal", "out_of_order")
    for prompt_mode in ("static", "adaptive"):
        calls = 0
        tokens: list[int] = []
        lat: list[float] = []
        answers: list[tuple[str | None, str | None]] = []
        templates: Counter = Counter()
        for v in variants:
            sc = generate_tea_scenario(v, seed=seed, fps=cfg.video.fps_target, randomize=True)
            run_dir = out_dir / "vlm_runs" / f"{prompt_mode}_{v}"
            c = offline_cfg(cfg, vlm={"prompt_mode": prompt_mode}, perception={"synthetic_noise": {"seed": seed}})
            out = run_session(c, sc, "hybrid", use_vlm=True, render=True, run_dir=run_dir, classifier=clf)
            vlm = out.get("vlm", {})
            calls += vlm.get("calls", 0)
            log = run_dir / c.vlm.log_file
            for line in log.read_text(encoding="utf-8").splitlines() if log.is_file() else []:
                row = json.loads(line)
                tokens.append(row["approx_prompt_tokens"])
                templates[row["template"]] += 1
                if row.get("latency_ms"):
                    lat.append(row["latency_ms"])
                answers.append((row.get("activity"), row.get("gt_activity")))
        entry: dict[str, Any] = {
            "vlm_calls": calls,
            "mean_prompt_tokens": round(float(np.mean(tokens)), 1) if tokens else 0,
            "templates": dict(templates),
            "mean_latency_ms": round(float(np.mean(lat)), 1) if lat else 0.0,
        }
        if real:
            scored = [(a, g) for a, g in answers if g is not None]
            entry["vlm_answer_accuracy"] = round(sum(a == g for a, g in scored) / len(scored), 4) if scored else None
            entry["answers_scored"] = len(scored)
        else:
            entry["vlm_answer_accuracy"] = "not measured: only the offline mock backend is available"
        res["modes"][prompt_mode] = entry
    return res


def exp_efficiency(cfg: Config, clf: ActivityClassifier, out_dir: Path) -> dict[str, Any]:
    sc = generate_tea_scenario("normal", fps=cfg.video.fps_target)
    minutes = len(sc.frames) / cfg.video.fps_target / 60.0
    res: dict[str, Any] = {"session_seconds": round(len(sc.frames) / cfg.video.fps_target, 1)}
    c = offline_cfg(cfg)
    out = run_session(c, sc, "hybrid", use_vlm=True, render=True, run_dir=out_dir / "eff_event", classifier=clf)
    res["pipeline_synthetic_perception"] = {
        "note": "full pipeline incl. rendering-free stages; perception replays simulator output (no detector)",
        "fps": out["timing"]["fps"],
        "stages_ms": {k: v["mean_ms"] for k, v in out["timing"]["stages"].items()},
    }
    res["vlm_calls_per_min_event_triggered"] = round(out["vlm"]["calls"] / minutes, 2)
    every = round(cfg.video.fps_target)
    c2 = offline_cfg(cfg, vlm={"triggers": {"every_n_frames": every}})
    out2 = run_session(c2, sc, "hybrid", use_vlm=True, render=True, run_dir=out_dir / "eff_fixed", classifier=clf)
    res["vlm_calls_per_min_fixed_1hz"] = round(out2["vlm"]["calls"] / minutes, 2)
    latency_figure(
        {k: v for k, v in res["pipeline_synthetic_perception"]["stages_ms"].items()},
        "Per-stage latency, synthetic tea session (mock VLM, CPU)",
        out_dir / "latency.png",
    )
    res["real_perception"] = real_perception_latency(cfg, sc)
    return res


def real_perception_latency(cfg: Config, sc: Scenario, n: int = 40) -> dict[str, Any]:
    """Detector + hand landmarker latency on real images (needs the model weights)."""
    import cv2

    try:
        import ultralytics

        from hbu.factory import build_real_perception
        from hbu.schemas import FrameContext
        from hbu.utils.timing import StageTimer

        vocab = ObjectVocabulary.from_file(cfg.path(cfg.vocabulary_file))
        c = cfg.updated({"hands": {"backend": "mediapipe"}})
        perc = build_real_perception(c, vocab)
        perc.start(None, None)
        img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "zidane.jpg"))
        img = cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1])))
        from hbu.utils.device import resolve_device

        timer = StageTimer()
        warmup = 3  # model loading and first-inference setup are excluded from the timing
        for i in range(warmup + n):
            ctx = FrameContext(i, i / cfg.video.fps_target, (img.shape[1], img.shape[0]))
            if i < warmup:
                perc.process(ctx, img)
                continue
            with timer.stage("detector+tracker+hands"):
                perc.process(ctx, img)
        perc.close()
        s = timer.summary()["detector+tracker+hands"]
        return {
            "image": "ultralytics/assets/zidane.jpg resized to 640 px",
            "frames": n,
            "warmup_frames_excluded": warmup,
            "mean_ms": s["mean_ms"],
            "p95_ms": s["p95_ms"],
            "device": resolve_device(cfg.perception.device),
            "persons_detected": len(ctx.persons),
            "hands_detected": len(ctx.hands),
        }
    except Exception as exc:  # weights not downloadable / packages missing
        return {"skipped": f"{type(exc).__name__}: {exc}"}


def exp_task(cfg: Config, clf: ActivityClassifier, seeds: list[int]) -> dict[str, Any]:
    res: dict[str, Any] = {"data": "SYNTHETIC tea sessions", "by_variant": {}}
    for v in VARIANTS:
        detected = total = false_done = 0
        delay_list: list[float] = []
        issue_hits = 0
        issue_expected = 0
        false_issue_runs = 0
        for s in seeds:
            sc = generate_tea_scenario(v, seed=s, fps=cfg.video.fps_target, randomize=True)
            c = offline_cfg(cfg, perception={"synthetic_noise": {"seed": s}})
            task = run_session(c, sc, "hybrid", classifier=clf)["task"]
            done = {r["step"]: r["frame"] for r in task["completions"]}
            gt = {seg["step"]: seg["complete_frame"] for seg in sc.step_segments}
            for step, gf in gt.items():
                total += 1
                if step in done:
                    detected += 1
                    delay_list.append((done[step] - gf) / sc.fps)
            false_done += len(set(done) - set(gt))
            kinds = {(i["type"], tuple(i.get("skipped", []))) for i in task["issues"]}
            if v == "skip_step":
                issue_expected += 1
                issue_hits += any(t == "missed" and "stir" in sk for t, sk in kinds)
            elif v == "out_of_order":
                issue_expected += 1
                issue_hits += any(t == "out_of_order" and "pour" in sk for t, sk in kinds)
            elif any(t in ("missed", "out_of_order") for t, _ in kinds):
                false_issue_runs += 1
        res["by_variant"][v] = {
            "sessions": len(seeds),
            "gt_steps": total,
            "step_detection_rate": round(detected / total, 4) if total else None,
            "mean_delay_s": round(float(np.mean(delay_list)), 2) if delay_list else None,
            "median_abs_delay_s": round(float(np.median(np.abs(delay_list))), 2) if delay_list else None,
            "false_step_completions": false_done,
            "issue_detection_rate": round(issue_hits / issue_expected, 4) if issue_expected else None,
            "runs_with_false_issue": false_issue_runs,
        }
    return res


def exp_feedback(cfg: Config, clf: ActivityClassifier, ann_path: Path) -> dict[str, Any]:
    ann = load_yaml(ann_path)
    res: dict[str, Any] = {
        "annotation": ann_path.relative_to(cfg.root).as_posix() if ann_path.is_relative_to(cfg.root) else str(ann_path),
        "annotated_by": ann.get("annotated_by"),
        "sessions": {},
    }
    for name, spec in ann["sessions"].items():
        sc = generate_tea_scenario(
            spec["variant"],
            seed=spec.get("seed", 0),
            fps=cfg.video.fps_target,
            randomize=bool(spec.get("randomize", False)),
        )
        out = run_session(offline_cfg(cfg), sc, "hybrid", classifier=clf)
        fb = out["feedback"]
        expected = spec["expected"]
        matched_fb: set[int] = set()
        hits = 0
        for e in expected:
            for i, f in enumerate(fb):
                if (
                    f["category"] == e["category"]
                    and e["contains"].lower() in f["text"].lower()
                    and e["window_s"][0] <= f["timestamp"] <= e["window_s"][1]
                ):
                    matched_fb.add(i)
                    hits += 1
                    break
        relevant = [i for i, f in enumerate(fb) if f["category"] != "descriptive"]
        forbidden = [
            f
            for f in fb
            for rule in spec.get("forbidden", [])
            if f["category"] == rule["category"] and rule.get("contains", "").lower() in f["text"].lower()
        ]
        texts = Counter(f["text"] for f in fb)
        res["sessions"][name] = {
            "variant": spec["variant"],
            "messages_emitted": len(fb),
            "non_descriptive_messages": len(relevant),
            "expected_messages": len(expected),
            "recall": round(hits / len(expected), 4) if expected else None,
            # precision is only meaningful when every expected message was annotated
            "precision_non_descriptive": round(len(matched_fb & set(relevant)) / len(relevant), 4)
            if relevant and spec.get("complete")
            else None,
            "forbidden_messages": len(forbidden),
            "repeated_texts": sum(c - 1 for c in texts.values() if c > 1),
            "suppressed": out["feedback_stats"]["suppressed"],
            "timeline": [(f["timestamp"], f["category"], f["text"]) for f in fb],
        }
    return res


def exp_medicine(
    cfg: Config, clf: ActivityClassifier, labels: list[str], seeds: list[int], out_dir: Path
) -> dict[str, Any]:
    """G. Take-medicine routine: activities, steps, a forgotten pill and a second dose."""
    res: dict[str, Any] = {
        "data": "SYNTHETIC (simulated take-medicine sessions, simulated perception)",
        "test_seeds": seeds,
        "variants": list(MEDICINE_VARIANTS),
        "activity": {},
        "task": {},
        "timelines": {},
    }
    task_cfg = {"active_task": MEDICINE_TASK}
    example = None
    for mode in MODES:
        y_t: list[str] = []
        y_p: list[str] = []
        for v in MEDICINE_VARIANTS:
            st: dict[str, Any] = {"gt_steps": 0, "detected": 0, "false_done": 0, "hits": 0, "expected": 0}
            st.update({"false_issue_runs": 0, "delays": [], "alert_delays": []})
            for s in seeds:
                sc = generate_medicine_scenario(v, seed=s, fps=cfg.video.fps_target, randomize=True)
                c = offline_cfg(cfg, perception={"synthetic_noise": {"seed": s}}, assist=task_cfg)
                out = run_session(c, sc, mode, classifier=clf)
                y_t += out["gt_labels"]
                y_p += out["pred_labels"]
                if mode != "hybrid":
                    continue
                if v == "double_dose" and s == seeds[0]:
                    example = (sc, out)
                task = out["task"]
                done = {r["step"]: r["frame"] for r in task["completions"]}
                gt = {seg["step"]: seg["complete_frame"] for seg in sc.step_segments if not seg.get("repeat")}
                for step, gf in gt.items():
                    st["gt_steps"] += 1
                    if step in done:
                        st["detected"] += 1
                        st["delays"].append((done[step] - gf) / sc.fps)
                st["false_done"] += len(set(done) - set(gt))
                issues = task["issues"]
                missed_pill = any(i["type"] == "missed" and "take_pill" in i.get("skipped", []) for i in issues)
                repeats = [i for i in issues if i["type"] == "repeated" and i["step"] == "take_pill"]
                if v == "forgot_pill":
                    st["expected"] += 1
                    st["hits"] += missed_pill
                    false_issue = bool(repeats)
                elif v == "double_dose":
                    st["expected"] += 1
                    st["hits"] += bool(repeats)
                    if repeats:  # alert time relative to the second pill reaching the mouth
                        seg = next(g for g in sc.step_segments if g.get("repeat"))
                        mouth = next(
                            f.frame_idx for f in sc.frames[seg["start"] : seg["end"] + 1] if f.activity == "taking_pill"
                        )
                        st["alert_delays"].append((repeats[0]["frame"] - mouth) / sc.fps)
                    false_issue = missed_pill or any(i["type"] in ("missed", "out_of_order") for i in issues)
                else:
                    false_issue = bool(issues)
                st["false_issue_runs"] += false_issue
            if mode == "hybrid":
                res["task"][v] = {
                    "sessions": len(seeds),
                    "gt_steps": st["gt_steps"],
                    "step_detection_rate": round(st["detected"] / st["gt_steps"], 4) if st["gt_steps"] else None,
                    "median_abs_delay_s": round(float(np.median(np.abs(st["delays"]))), 2) if st["delays"] else None,
                    "false_step_completions": st["false_done"],
                    "issue_detection_rate": round(st["hits"] / st["expected"], 4) if st["expected"] else None,
                    "runs_with_false_issue": st["false_issue_runs"],
                    "alert_delay_s": [round(d, 2) for d in st["alert_delays"]] or None,
                }
        m = metrics(y_t, y_p, labels)
        if mode != "hybrid":
            m.pop("per_class")
        res["activity"][mode] = m
    # Canonical (non-randomised) sessions: what the assistant says, for the report.
    for v in MEDICINE_VARIANTS:
        sc = generate_medicine_scenario(v, fps=cfg.video.fps_target)
        out = run_session(offline_cfg(cfg, assist=task_cfg), sc, "hybrid", classifier=clf)
        texts = Counter(f["text"] for f in out["feedback"])
        res["timelines"][v] = {
            "gt_steps_s": [(g["step"], round(g["complete_frame"] / sc.fps, 1)) for g in sc.step_segments],
            "feedback": [(f["timestamp"], f["category"], f["text"]) for f in out["feedback"]],
            "repeated_texts": sum(c - 1 for c in texts.values() if c > 1),
        }
    if example is not None:
        sc, out = example
        timeline_figure(
            {
                "ground truth": [
                    {"activity_label": a, "start_frame": s, "end_frame": e} for a, s, e in _runs(sc.activity_labels)
                ],
                "recognised (hybrid)": out["activity_events"],
            },
            sc.fps,
            f"Take-medicine session, double dose (SYNTHETIC, seed {sc.seed}): ground truth vs recognised",
            out_dir / "timeline_medicine.png",
            markers=[{"t": g["complete_frame"] / sc.fps, "label": g["step"]} for g in sc.step_segments],
        )
    return res


def exp_real(cfg: Config, labels: list[str]) -> dict[str, Any]:
    folder = cfg.path("data/labeled/make_tea")
    clips = (
        sorted(p for p in folder.glob("*") if p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv"))
        if folder.is_dir()
        else []
    )
    annotated = [c for c in clips if c.with_suffix(".json").is_file()]
    res: dict[str, Any] = {"folder": str(folder), "clips_found": len(clips), "clips_with_annotation": len(annotated)}
    if not annotated:
        res["note"] = "No annotated real tea-making clips: no real-data results reported (see docs/RECORDING_GUIDE.md)."
        return res
    from hbu.activity.dataset import label_at, load_clip_annotation
    from hbu.app.service import analyze_video

    y_t: list[str] = []
    y_p: list[str] = []
    steps_total = steps_found = 0
    for clip in annotated:
        segs = load_clip_annotation(clip.with_suffix(".json"))
        c = offline_cfg(cfg, perception={"mode": "real"})
        result, data = analyze_video(c, clip, cfg.path("outputs/eval/real_runs") / clip.stem)
        fps = data["meta"]["fps_processed"]
        n = data["meta"]["frames"]
        y_p += frame_labels(_events(data), n)
        y_t += [label_at(segs, i / fps) for i in range(n)]
        gt_steps = {s["step"] for s in segs if s.get("step")}
        found = {r["step"] for r in data.get("task", {}).get("completions", [])}
        steps_total += len(gt_steps)
        steps_found += len(gt_steps & found)
    res["activity"] = metrics(y_t, y_p, labels)
    res["step_detection_rate"] = round(steps_found / steps_total, 4) if steps_total else None
    res["data"] = "REAL"
    return res


# ---------------------------------------------------------------------- report
def fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def write_report(r: dict[str, Any], path: Path) -> None:
    L: list[str] = [f"# Evaluation results (generated by scripts/evaluate.py, {r['generated']})", ""]
    L.append("All tables marked SYNTHETIC use the tea / medicine scene simulator with simulated perception.\n")
    a = r["activity"]
    L += [
        "## A. Activity recognition (SYNTHETIC, held-out sessions, per-frame)",
        "",
        f"Test seeds: {a['test_seeds']}, variants: {', '.join(a['variants'])}.",
        "",
        "Accuracy counts an \"unclear\" frame as wrong; *unclear* is the share of frames the system",
        "declined to label, and *accuracy (decided)* covers only the frames it did label.",
        "",
        "| mode | frames | accuracy | macro-F1 | unclear | accuracy (decided) |",
        "|---|---|---|---|---|---|",
    ]
    for m, d in a["modes"].items():
        L.append(
            f"| {m} | {d['frames']} | {fmt(d['accuracy'])} | {fmt(d['macro_f1'])} | {fmt(d['unclear_rate'])} "
            f"| {fmt(d['accuracy_decided'])} |"
        )
    L += ["", "Per variant (hybrid):", "", "| variant | accuracy | macro-F1 | unclear |", "|---|---|---|---|"]
    for v, d in a["modes"]["hybrid"]["by_variant"].items():
        L.append(f"| {v} | {fmt(d['accuracy'])} | {fmt(d['macro_f1'])} | {fmt(d['unclear_rate'])} |")
    L += ["", "Per class (hybrid):", "", "| activity | precision | recall | F1 | support |", "|---|---|---|---|---|"]
    for k, d in a["modes"]["hybrid"]["per_class"].items():
        L.append(f"| {k} | {fmt(d['precision'])} | {fmt(d['recall'])} | {fmt(d['f1-score'])} | {int(d['support'])} |")
    b = r["vlm"]
    L += [
        "",
        "## B. VLM prompt ablation (SYNTHETIC rendered sessions)",
        "",
        f"Backends available: {b['backends_available']}; real backend: {b['real_backend']}.",
        "",
        "| prompt | VLM calls | mean prompt tokens (approx) | mean latency ms | VLM answer accuracy |",
        "|---|---|---|---|---|",
    ]
    for m, d in b["modes"].items():
        L.append(
            f"| {m} | {d['vlm_calls']} | {d['mean_prompt_tokens']} | {d['mean_latency_ms']} | {d['vlm_answer_accuracy']} |"
        )
    L += ["", f"Adaptive templates used: {b['modes']['adaptive']['templates']}"]
    e = r["efficiency"]
    p = e["pipeline_synthetic_perception"]
    L += [
        "",
        "## C. Efficiency (CPU)",
        "",
        f"Synthetic tea session of {e['session_seconds']} s: {p['fps']} FPS for the full pipeline with "
        "simulated perception and the mock VLM.",
        "",
        "| stage | mean ms / frame |",
        "|---|---|",
    ]
    for k, v in p["stages_ms"].items():
        L.append(f"| {k} | {v} |")
    L += [
        "",
        f"VLM calls per minute: event-triggered {e['vlm_calls_per_min_event_triggered']}, "
        f"fixed 1 Hz baseline {e['vlm_calls_per_min_fixed_1hz']}.",
        "",
    ]
    rp = e["real_perception"]
    if "skipped" in rp:
        L.append(f"Real-model perception latency: skipped ({rp['skipped']}).")
    else:
        L.append(
            f"Real-model perception (YOLOv8n + ByteTrack + MediaPipe hands) on {rp['image']}: "
            f"mean {rp['mean_ms']} ms, p95 {rp['p95_ms']} ms per frame over {rp['frames']} frames "
            f"(device {rp['device']})."
        )
    t = r["task"]
    L += [
        "",
        "## D. Tea task tracking (SYNTHETIC) (routine, dormant in the app since Q3)",
        "",
        "| variant | sessions | GT steps | step detection | mean delay s | median abs delay s | false completions | issue detected | runs with false issue |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for v, d in t["by_variant"].items():
        L.append(
            f"| {v} | {d['sessions']} | {d['gt_steps']} | {fmt(d['step_detection_rate'])} | {d['mean_delay_s']} | "
            f"{d['median_abs_delay_s']} | {d['false_step_completions']} | {fmt(d['issue_detection_rate'])} | "
            f"{d['runs_with_false_issue']} |"
        )
    f = r["feedback"]
    L += [
        "",
        "## E. Feedback appropriateness (SYNTHETIC, hand-annotated expectations)",
        "",
        f"Annotation: `{f['annotation']}` ({f['annotated_by']}).",
        "",
        "| session | emitted | non-descriptive | expected | recall | precision (non-descriptive) | forbidden | repeats | suppressed |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, d in f["sessions"].items():
        L.append(
            f"| {name} | {d['messages_emitted']} | {d['non_descriptive_messages']} | {d['expected_messages']} | "
            f"{fmt(d['recall'])} | {fmt(d['precision_non_descriptive'])} | {d['forbidden_messages']} | "
            f"{d['repeated_texts']} | {d['suppressed']} |"
        )
    re_ = r["real"]
    L += ["", "## F. Real clips", ""]
    if "activity" in re_:
        L.append(
            f"{re_['clips_with_annotation']} annotated clips: accuracy {fmt(re_['activity']['accuracy'])}, "
            f"macro-F1 {fmt(re_['activity']['macro_f1'])}, step detection {fmt(re_['step_detection_rate'])}."
        )
    else:
        L.append(re_["note"])
    md = r["medicine"]
    L += [
        "",
        "## G. Take-medicine routine (SYNTHETIC, reported separately) (routine, dormant in the app since Q3)",
        "",
        f"Routine `{MEDICINE_TASK}`: pour water -> take one pill -> drink. Test seeds: {md['test_seeds']}, "
        f"variants: {', '.join(md['variants'])}. The simulated jug and pill bottle carry COCO labels "
        "(vase, bottle) and are mapped by the routine's object_overrides.",
        "",
        "Activity recognition (per frame):",
        "",
        "| mode | frames | accuracy | macro-F1 |",
        "|---|---|---|---|",
    ]
    for m, d in md["activity"].items():
        L.append(f"| {m} | {d['frames']} | {fmt(d['accuracy'])} | {fmt(d['macro_f1'])} |")
    L += ["", "Per class (hybrid):", "", "| activity | precision | recall | F1 | support |", "|---|---|---|---|---|"]
    for k, d in md["activity"]["hybrid"]["per_class"].items():
        L.append(f"| {k} | {fmt(d['precision'])} | {fmt(d['recall'])} | {fmt(d['f1-score'])} | {int(d['support'])} |")
    L += [
        "",
        "Task tracking (hybrid). Issue detected = the missed pill (forgot_pill) or the double-dose alert "
        "(double_dose). Alert delay = alert time minus the moment the second pill reaches the mouth.",
        "",
        "| variant | sessions | GT steps | step detection | median abs delay s | false completions | issue detected | runs with false issue | alert delay s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for v, d in md["task"].items():
        L.append(
            f"| {v} | {d['sessions']} | {d['gt_steps']} | {fmt(d['step_detection_rate'])} | {d['median_abs_delay_s']} | "
            f"{d['false_step_completions']} | {fmt(d['issue_detection_rate'])} | {d['runs_with_false_issue']} | "
            f"{d['alert_delay_s'] if d['alert_delay_s'] else 'n/a'} |"
        )
    L += ["", "What the assistant said in the canonical sessions (seed 0, no randomisation):"]
    for v, d in md["timelines"].items():
        steps = ", ".join(f"{s} {t} s" for s, t in d["gt_steps_s"])
        L += ["", f"*{v}* (ground-truth step ends: {steps}; repeated texts: {d['repeated_texts']})", ""]
        L += [f"- {t:.1f} s [{c}] {text}" for t, c, text in d["feedback"]]
    if "falls" in r:
        L += ["", *falls_markdown(r["falls"])]
    L += extra_markdown(r)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def exp_brush(cfg: Config, clf: ActivityClassifier, labels: list[str], seeds: list[int]) -> dict[str, Any]:
    """I. Brush-teeth routine: activities, steps, and a skipped brushing step (SYNTHETIC)."""
    res: dict[str, Any] = {
        "data": "SYNTHETIC (simulated tooth-brushing sessions, simulated perception)",
        "test_seeds": seeds,
        "variants": list(BRUSH_VARIANTS),
        "activity": {},
        "task": {},
        "timelines": {},
    }
    task_cfg = {"active_task": "brush_teeth"}
    for mode in MODES:
        y_t: list[str] = []
        y_p: list[str] = []
        for v in BRUSH_VARIANTS:
            st = {"gt_steps": 0, "detected": 0, "false_done": 0, "hits": 0, "expected": 0, "false_issue_runs": 0}
            delays: list[float] = []
            for s in seeds:
                sc = generate_scenario("brush", v, seed=s, fps=cfg.video.fps_target, randomize=True)
                c = offline_cfg(cfg, perception={"synthetic_noise": {"seed": s}}, assist=task_cfg)
                out = run_session(c, sc, mode, classifier=clf)
                y_t += out["gt_labels"]
                y_p += out["pred_labels"]
                if mode != "hybrid":
                    continue
                task = out["task"]
                done = {r["step"]: r["frame"] for r in task["completions"]}
                gt = {seg["step"]: seg["complete_frame"] for seg in sc.step_segments}
                for step, gf in gt.items():
                    st["gt_steps"] += 1
                    if step in done:
                        st["detected"] += 1
                        delays.append((done[step] - gf) / sc.fps)
                st["false_done"] += len(set(done) - set(gt))
                skipped = any(i["type"] == "missed" and "brush" in i.get("skipped", []) for i in task["issues"])
                if v == "skip_brush":
                    st["expected"] += 1
                    st["hits"] += skipped
                elif task["issues"]:
                    st["false_issue_runs"] += 1
            if mode == "hybrid":
                res["task"][v] = {
                    "sessions": len(seeds),
                    "gt_steps": st["gt_steps"],
                    "step_detection_rate": round(st["detected"] / st["gt_steps"], 4) if st["gt_steps"] else None,
                    "median_abs_delay_s": round(float(np.median(np.abs(delays))), 2) if delays else None,
                    "false_step_completions": st["false_done"],
                    "issue_detection_rate": round(st["hits"] / st["expected"], 4) if st["expected"] else None,
                    "runs_with_false_issue": st["false_issue_runs"],
                }
        m = metrics(y_t, y_p, labels)
        if mode != "hybrid":
            m.pop("per_class")
        res["activity"][mode] = m
    for v in BRUSH_VARIANTS:
        sc = generate_scenario("brush", v, fps=cfg.video.fps_target)
        out = run_session(offline_cfg(cfg, assist=task_cfg), sc, "hybrid", classifier=clf)
        res["timelines"][v] = {
            "gt_steps_s": [(g["step"], round(g["complete_frame"] / sc.fps, 1)) for g in sc.step_segments],
            "feedback": [(f["timestamp"], f["category"], f["text"]) for f in out["feedback"]],
        }
    return res


def lane_run(
    cfg: Config,
    sample: str,
    lane_fps: float,
    seed: int = 0,
    actual_fps: float | None = None,
    tasks: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One routine through the LIVE task lane (scaled windows, real-time stamps) with simulated perception.
    ``actual_fps``: the lane is configured for ``lane_fps`` but only manages this many frames per second.
    ``tasks``: other ``tasks`` settings (e.g. the detection intervals)."""
    from hbu.alerts import MockPlayer, MockSink
    from hbu.factory import build_pipeline
    from hbu.live.monitor import LiveMonitor
    from hbu.pose.estimator import MockPoseEstimator

    scen, variant = split_sample(sample)
    sc = generate_scenario(scen, variant, seed=seed, fps=15.0, randomize=seed > 0)
    c = offline_cfg(cfg, perception={"synthetic_noise": {"seed": seed}})
    scfg = safety_config(cfg).updated({"tasks": {"routine_fps": {}, **(tasks or {}), "fps": lane_fps}})
    m = LiveMonitor(
        c, scfg, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()], speak=lambda _: None
    )
    m.start_task(scenario_task(scen), pipeline_factory=lambda lc: build_pipeline(lc, scenario=sc, annotate=False),
                 threaded=False)  # fmt: skip
    t = 0.0
    while t <= sc.frames[-1].timestamp:
        m.task_lane.step(None, t, (sc.width, sc.height))
        t += 1.0 / (actual_fps or lane_fps)
    st = m.task_status()
    m.close()
    gt = [seg["step"] for seg in sc.step_segments if not seg.get("repeat")]
    done = [s["step_id"] for s in st["task"]["steps"] if s["status"] in ("done", "done_late")]
    return {"gt": gt, "done": done, "issues": sorted({i["type"] for i in st["issues"]})}


EXPECTED_ISSUE = {"tea_skip_step": "missed", "tea_out_of_order": "out_of_order", "medicine_forgot_pill": "missed",
                  "medicine_double_dose": "repeated", "brush_skip_brush": "missed"}  # fmt: skip


def exp_frame_rate(cfg: Config, quick: bool) -> dict[str, Any]:
    """J. Frame-rate robustness (SYNTHETIC): fall alarm timing from 2 to 30 fps, and the live task lane at
    3, 5 and 8 frames/s (activity, interaction and tracking windows scaled to real time)."""
    from hbu.safety.fall_eval import SAMPLES, expected_alarm_t, run_frames
    from hbu.synthetic.skeleton import scenario as skeleton

    scfg = safety_config(cfg)
    falls: dict[str, Any] = {}
    for name in ("fall_no_recovery", "fall_no_movement", "fall_clutch_chest"):
        spec = SAMPLES[name]
        row = {"expected_alarm_t": expected_alarm_t(spec, scfg)}
        for fps in (2, 3, 5, 10, 15, 30):
            row[str(fps)] = run_frames(cfg, scfg, skeleton(spec.scenario, fps))["alarm_t"]
        falls[name] = row
    seeds = [0, 1] if quick else [0, 1, 2]
    lane: dict[str, Any] = {}
    for sample in ("tea_normal", "tea_skip_step", "tea_out_of_order", "tea_rushed", "tea_no_sugar",
                   "medicine_normal", "medicine_forgot_pill", "medicine_double_dose", "brush_normal",
                   "brush_skip_brush"):  # fmt: skip
        row = {}
        for fps, actual in ((3.0, None), (5.0, None), (8.0, None), (5.0, 4.0), (5.0, 3.0)):
            ok = 0
            for seed in seeds:
                r = lane_run(cfg, sample, fps, seed, actual)
                steps_ok = set(r["gt"]) <= set(r["done"])
                issue_ok = EXPECTED_ISSUE[sample] in r["issues"] if sample in EXPECTED_ISSUE else not r["issues"]
                ok += steps_ok and issue_ok
            row[f"{fps:g}" if actual is None else f"{fps:g}@{actual:g}"] = f"{ok}/{len(seeds)}"
        lane[sample] = row
    return {"data": "SYNTHETIC", "fall_alarm_t_by_fps": falls, "task_lane_correct_by_fps": lane, "lane_seeds": seeds}


LANE_SETTINGS = {  # name -> (tasks settings incl. the nominal fps, frames/s actually reached or None)
    "5 fps, detect every frame (0.2 s)": ({"fps": 5.0, "detect_interval_s": 0.2}, None),
    "5 fps, detect 0.4 s": ({"fps": 5.0, "detect_interval_s": 0.4}, None),
    "5 fps, detect 0.8 s": ({"fps": 5.0, "detect_interval_s": 0.8}, None),
    "5 fps, detect 0.2 s, hands 0.4 s": ({"fps": 5.0, "detect_interval_s": 0.2, "hands_interval_s": 0.4}, None),
    "5 fps set, 4 reached, detect 0.2 s": ({"fps": 5.0, "detect_interval_s": 0.2}, 4.0),
    "5 fps set, 2.5 reached (CPU cap), detect 0.2 s": ({"fps": 5.0, "detect_interval_s": 0.2}, 2.5),
    "3 fps, detect every frame (0.33 s)": ({"fps": 3.0, "detect_interval_s": 0.33}, None),
    "3 fps, detect 0.8 s": ({"fps": 3.0, "detect_interval_s": 0.8}, None),
    "2 fps, detect every frame (0.5 s)": ({"fps": 2.0, "detect_interval_s": 0.5}, None),
}


def exp_lane_settings(cfg: Config, quick: bool) -> dict[str, Any]:
    """L. Live task-lane settings (SYNTHETIC): sessions still correct (every step and the expected issue)
    per routine, for the lane rate, the detection intervals and the rate a CPU cap leaves."""
    seeds = [0, 1] if quick else [0, 1, 2]
    routines = {"tea": ("tea_normal", "tea_skip_step", "tea_out_of_order", "tea_rushed", "tea_no_sugar"),
                "medicine": ("medicine_normal", "medicine_forgot_pill", "medicine_double_dose"),
                "brush": ("brush_normal", "brush_skip_brush")}  # fmt: skip
    out: dict[str, Any] = {}
    for name, (tasks, actual) in LANE_SETTINGS.items():
        row = {}
        for routine, samples in routines.items():
            ok = 0
            for sample in samples:
                for seed in seeds:
                    rest = {k: v for k, v in tasks.items() if k != "fps"}
                    r = lane_run(cfg, sample, tasks["fps"], seed, actual, rest)
                    issue_ok = EXPECTED_ISSUE[sample] in r["issues"] if sample in EXPECTED_ISSUE else not r["issues"]
                    ok += set(r["gt"]) <= set(r["done"]) and issue_ok
            row[routine] = f"{ok}/{len(samples) * len(seeds)}"
        out[name] = row
    return {"data": "SYNTHETIC", "seeds": seeds, "correct_by_setting": out}


def exp_live_merge(seconds: float, cached: bool = False) -> dict[str, Any]:
    """K. Frame rate of the combined live pipeline on THIS computer (real models, CPU, a video file)."""
    import subprocess

    path = Path(__file__).resolve().parents[1] / "outputs" / "eval" / "live_merge.json"
    if cached:  # the benchmark was run separately (e.g. while the camera user's monitor was paused)
        if not path.is_file():
            return {"skipped": "no saved benchmark (run scripts/live_merge_benchmark.py)"}
        data = json.loads(path.read_text(encoding="utf-8"))
        data["measured_at"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime))
        return data
    script = Path(__file__).resolve().parent / "live_merge_benchmark.py"
    r = subprocess.run([sys.executable, str(script), "--seconds", str(seconds)], capture_output=True, text=True)
    if r.returncode != 0 or not path.is_file():
        return {"skipped": f"benchmark failed (exit {r.returncode})"}
    return json.loads(path.read_text(encoding="utf-8"))


def extra_markdown(r: dict[str, Any]) -> list[str]:
    """Sections I (brush teeth), J (frame-rate robustness), K (live pipeline frame rate)."""
    L: list[str] = []
    b = r.get("brush")
    if b:
        L += ["## I. Brush-teeth routine (SYNTHETIC) (routine, dormant in the app since Q3)", "", f"Test seeds {b['test_seeds']}, variants {', '.join(b['variants'])}.", "",
              "| mode | frames | accuracy | macro-F1 |", "|---|---|---|---|"]  # fmt: skip
        for m, d in b["activity"].items():
            L.append(f"| {m} | {d['frames']} | {fmt(d['accuracy'])} | {fmt(d['macro_f1'])} |")
        L += ["", "| variant | sessions | GT steps | step detection | median abs delay (s) | false completions | "
              "skipped step detected | runs with a false issue |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for v, d in b["task"].items():
            L.append(f"| {v} | {d['sessions']} | {d['gt_steps']} | {fmt(d['step_detection_rate'])} | "
                     f"{d['median_abs_delay_s']} | {d['false_step_completions']} | {fmt(d['issue_detection_rate'])} | "
                     f"{d['runs_with_false_issue']} |")  # fmt: skip
        L += [
            "",
            "Simulated brushing lasts a few seconds (the routine asks for two minutes; duration is not checked).",
            "",
        ]
    fr = r.get("frame_rate")
    if fr:
        L += ["## J. Frame-rate robustness (SYNTHETIC)", "",
              "Fall alarm time (s, from the start of the scripted session) at different camera frame rates:", "",
              "| scenario | expected | 2 fps | 3 fps | 5 fps | 10 fps | 15 fps | 30 fps |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for name, row in fr["fall_alarm_t_by_fps"].items():
            cells = " | ".join(str(row[k]) for k in ("2", "3", "5", "10", "15", "30"))
            L.append(f"| {name} | {row['expected_alarm_t']} | {cells} |")
        L += ["", f"Live task lane (scaled windows, real-time stamps), sessions with every step and the expected "
              f"issue detected (seeds {fr['lane_seeds']}):", "", "| sample | 3 fps | 5 fps | 8 fps | 5 fps set, 4 reached | 5 fps set, 3 reached |", "|---|---|---|---|---|---|"]  # fmt: skip
        for name, row in fr["task_lane_correct_by_fps"].items():
            L.append(
                f"| {name} | {row['3']} | {row['5']} | {row['8']} | {row.get('5@4', '-')} | {row.get('5@3', '-')} |"
            )
        L.append("")
    lm = r.get("live_merge")
    if lm and "skipped" not in lm:
        L += ["## K. Live pipeline frame rate (REAL models on the development laptop, CPU)", "",
              f"Source {lm['source']} (read at real-time pace, looped), {lm['cpu_cores']} logical cores"
              + (f", measured {lm['measured_at']} by scripts/live_merge_benchmark.py. " if lm.get("measured_at") else ". ")
              + "Not a controlled benchmark: other programs (editor, browser) were running.", "",
              "| phase | fall-lane fps | fall ms/frame | task-lane fps | task ms/frame | CPU % (all cores) | memory MB |",
              "|---|---|---|---|---|---|---|"]  # fmt: skip
        for name, d in (("fall lane only", lm["fall_only"]), (f"fall lane + {lm['routine']}", lm["fall_plus_tasks"])):
            L.append(f"| {name} | {d['fall_fps']} | {d['fall_ms']} | {d['task_fps']} | {d['task_ms'] or '-'} | "
                     f"{d['cpu_percent_of_all_cores']} | {d['rss_mb']} |")  # fmt: skip
        L.append("")
    elif lm:
        L += ["## K. Live pipeline frame rate", "", f"Not measured: {lm['skipped']}", ""]
    ls = r.get("lane_settings")
    if ls:
        L += ["## L. Live task-lane settings (SYNTHETIC) (routine, dormant in the app since Q3)", "",
              f"Sessions with every step and the expected issue detected (seeds {ls['seeds']}). "
              "The simulation only withholds detections and hand landmarks between the intervals; it does not "
              "model detector errors.", "", "| setting | tea | medicine | brush teeth |", "|---|---|---|---|"]  # fmt: skip
        for name, row in ls["correct_by_setting"].items():
            L.append(f"| {name} | {row['tea']} | {row['medicine']} | {row['brush']} |")
        L.append("")
    ck = r.get("cooking")
    if ck:
        L += ["## M. Food preparation (SYNTHETIC cooking scene, PROPOSED definitions, Step 15)", "",
              f"Seeds {ck['seeds']}, randomized layout and timing. Per-frame accuracy against the scripted labels and "
              "whether the activity flow came out in the scripted order. Rules only (the trained classifier does not "
              "know these activities); not real video.", "",
              "| seed | frame accuracy | flow found | flow in order |", "|---|---|---|---|"]  # fmt: skip
        for row in ck["runs"]:
            L.append(f"| {row['seed']} | {row['accuracy']} | {' -> '.join(row['flow'])} | {row['in_order']} |")
        L += ["", f"Recall per activity: {ck['recall']}", ""]
    return L


def exp_cooking(cfg: Config, quick: bool) -> dict[str, Any]:
    """M. The SYNTHETIC cooking scene (Step 15): per-frame accuracy and the activity flow."""
    from hbu.factory import build_pipeline
    from hbu.synthetic.cooking_scenario import FLOW, generate_cooking_scenario

    seeds = list(range(100, 102 if quick else 105))
    runs, hit, tot = [], Counter(), Counter()
    for seed in seeds:
        sc = generate_cooking_scenario(seed=seed, randomize=True)
        pipe = build_pipeline(cfg, scenario=sc, annotate=False)
        pipe.start(None, None)
        for f in sc.frames:
            pipe.process_frame(None, f.frame_idx, f.timestamp, (sc.width, sc.height))
        events = pipe.finish()["activity_events"]
        pred = ["idle"] * len(sc.frames)
        for e in events:
            for i in range(e["start_frame"], min(len(pred), e["end_frame"] + 1)):
                pred[i] = e["activity_label"]
        gt = [f.activity for f in sc.frames]
        for g, p_ in zip(gt, pred, strict=True):
            if g in FLOW:
                tot[g] += 1
                hit[g] += g == p_
        found = [e["activity_label"] for e in events if e["activity_label"] in FLOW]
        flow = [x for i, x in enumerate(found) if i == 0 or found[i - 1] != x]
        acc = sum(g == p_ for g, p_ in zip(gt, pred, strict=True)) / len(gt)
        runs.append({"seed": seed, "accuracy": round(acc, 3), "flow": flow, "in_order": flow == FLOW})
    return {"seeds": seeds, "runs": runs, "recall": {k: round(hit[k] / tot[k], 3) for k in FLOW if tot[k]}}


def exp_falls(cfg: Config, quick: bool) -> dict[str, Any]:
    """H. Fall monitoring: SYNTHETIC scenarios through the live monitor; body actions; real clips."""
    scfg = safety_config(cfg)
    seeds = list(range(100, 102 if quick else 105))
    path = cfg.path(scfg.actions.model)
    clf = BodyActionClassifier.load(path)
    if clf is None:  # trained on seeds 0..19, never on the evaluation seeds
        clf = train_body_classifier()
        clf.save(path)
    return {
        "samples": evaluate_samples(cfg, scfg, seeds, [3, 10]),
        "body_actions": evaluate_body_actions(clf, seeds, [3, 10]),
        "body_classifier": {k: v for k, v in clf.meta.items() if k != "classes"},
        "real": evaluate_labeled(cfg, scfg, cfg.path("data/labeled/falls")),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="2 test sessions per variant instead of 5")
    ap.add_argument("--out", default="outputs/eval")
    ap.add_argument("--train-seeds", type=int, default=20)
    ap.add_argument("--falls-only", action="store_true", help="only section H (fall monitoring); keeps A-G")
    ap.add_argument("--live-seconds", type=float, default=20.0, help="K: seconds per phase of the live benchmark")
    ap.add_argument("--no-live", action="store_true", help="skip K (real models on this PC)")
    ap.add_argument("--live-cached", action="store_true", help="K from outputs/eval/live_merge.json (run separately)")
    args = ap.parse_args()
    setup_logging("WARNING")
    cfg = load_config()
    out_dir = cfg.path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.falls_only:
        print("H. fall monitoring ...")
        falls = exp_falls(cfg, args.quick)
        old = out_dir / "results.json"
        if old.is_file():
            results = json.loads(old.read_text(encoding="utf-8"))
            results["falls"] = falls
            write_json(old, results)
            write_report(results, out_dir / "results.md")
        else:
            lines = ["# Evaluation results (scripts/evaluate.py --falls-only)", "", *falls_markdown(falls)]
            (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(falls_markdown(falls)))
        return
    vocab = ObjectVocabulary.from_file(cfg.path(cfg.vocabulary_file))
    labels = list((load_yaml(cfg.path(cfg.activity.activities_file)) or {})["activities"])
    clf = ensure_classifier(cfg, vocab, args.train_seeds)
    seeds = list(range(TEST_SEED_OFFSET, TEST_SEED_OFFSET + (2 if args.quick else 5)))
    t0 = time.time()
    results: dict[str, Any] = {"generated": time.strftime("%Y-%m-%d %H:%M"), "classifier": clf.meta}
    print("A. activity recognition ...")
    results["activity"], sessions = exp_activity(cfg, clf, labels, seeds, out_dir)
    sc, out = sessions["example"]
    gt_events = []
    for lbl, start, end in _runs(sc.activity_labels):
        gt_events.append({"activity_label": lbl, "start_frame": start, "end_frame": end})
    timeline_figure(
        {"ground truth": gt_events, "recognised (hybrid)": out["activity_events"]},
        sc.fps,
        f"Tea session (SYNTHETIC, seed {sc.seed}): ground truth vs recognised",
        out_dir / "timeline_example.png",
        markers=[{"t": s["complete_frame"] / sc.fps, "label": s["step"]} for s in sc.step_segments],
    )
    bar_figure(
        list(results["activity"]["modes"]),
        [d["macro_f1"] for d in results["activity"]["modes"].values()],
        "Activity macro-F1 by fusion mode (SYNTHETIC tea sessions)",
        "macro-F1",
        out_dir / "ablation_f1.png",
        xlim=(0, 1),
    )
    print("B. VLM ablation ...")
    results["vlm"] = exp_vlm(cfg, labels, clf, out_dir, seeds[0])
    print("C. efficiency ...")
    results["efficiency"] = exp_efficiency(cfg, clf, out_dir)
    print("D. task tracking ...")
    results["task"] = exp_task(cfg, clf, seeds)
    print("E. feedback appropriateness ...")
    results["feedback"] = exp_feedback(cfg, clf, cfg.path("data/annotations/tea_feedback_expected.yaml"))
    print("F. real clips ...")
    results["real"] = exp_real(cfg, labels)
    print("G. take-medicine routine ...")
    results["medicine"] = exp_medicine(cfg, clf, labels, seeds, out_dir)
    print("H. fall monitoring ...")
    results["falls"] = exp_falls(cfg, args.quick)
    print("I. brush-teeth routine ...")
    results["brush"] = exp_brush(cfg, clf, labels, seeds)
    print("J. frame-rate robustness ...")
    results["frame_rate"] = exp_frame_rate(cfg, args.quick)
    print("L. live task-lane settings ...")
    results["lane_settings"] = exp_lane_settings(cfg, args.quick)
    print("M. food preparation (SYNTHETIC) ...")
    results["cooking"] = exp_cooking(cfg, args.quick)
    if not args.no_live:
        print("K. live pipeline frame rate (real models, this PC) ...")
        results["live_merge"] = exp_live_merge(args.live_seconds, cached=args.live_cached)
    results["runtime_s"] = round(time.time() - t0, 1)
    write_json(out_dir / "results.json", results)
    write_report(results, out_dir / "results.md")
    save_failures(cfg, sessions, out_dir / "failures")
    figures = cfg.path("docs/figures")  # the docs reference these copies (outputs/ is git-ignored)
    figures.mkdir(parents=True, exist_ok=True)
    for png in out_dir.glob("*.png"):
        shutil.copy2(png, figures / png.name)
    print((out_dir / "results.md").read_text(encoding="utf-8"))


def _runs(labels: list[str]) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            out.append((labels[start], start, i - 1))
            start = i
    return out


def save_failures(cfg: Config, sessions: dict[str, Any], folder: Path, max_cases: int = 4) -> None:
    """Save annotated frames from the longest wrong stretches of the example session."""
    import cv2

    sc, out = sessions["example"]
    gt, pred = out["gt_labels"], out["pred_labels"]
    wrong = [
        (lbl, s, e)
        for lbl, s, e in _runs([f"{g}|{p}" for g, p in zip(gt, pred, strict=False)])
        if lbl.split("|")[0] != lbl.split("|")[1]
    ]
    wrong.sort(key=lambda r: r[2] - r[1], reverse=True)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.jpg"):
        old.unlink()
    for lbl, s, e in wrong[:max_cases]:
        g, p = lbl.split("|")
        mid = (s + e) // 2
        img = render_frame(sc.frames[mid], sc.width, sc.height)
        cv2.putText(
            img,
            f"GT {g} / predicted {p} ({(e - s + 1) / sc.fps:.1f} s)",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 200),
            1,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(folder / f"f{mid:04d}_gt-{g}_pred-{p}.jpg"), img)


if __name__ == "__main__":
    main()
