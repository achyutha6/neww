"""Frame rate of the combined live pipeline (fall lane + task lane) on this computer.

    python scripts/live_merge_benchmark.py [--source data/samples/tea_normal.mp4] [--seconds 40]
    python scripts/live_merge_benchmark.py --source 0          # the webcam (must be free)
    python scripts/live_merge_benchmark.py --routine take_medicine_reminder --task imgsz=320 --name my_run
    python scripts/live_merge_benchmark.py --profile balanced --routine= --name profile_balanced

Phase 1: fall lane only (pose, fall logic, body actions). Phase 2: the same plus the task
lane running "Make tea" (detector + tracker, hand landmarks, interactions, activity,
task state machine, mock VLM, feedback). Real models, CPU. Reports the fall-lane rate
(it must not collapse when tasks run; also per 2 s of real time: the lowest rate, the share of
samples at >= tasks.min_fall_fps and the share with the analysis paused by the fall gate), the
task-lane rate, CPU and memory. Results:
outputs/eval/live_merge.{json,md}. No sound, nothing recorded.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import psutil  # noqa: E402

from hbu.alerts import MockPlayer, MockSink  # noqa: E402
from hbu.config import load_config  # noqa: E402
from hbu.live.monitor import LiveMonitor  # noqa: E402
from hbu.safety.config import load_safety_config  # noqa: E402


def phase(m: LiveMonitor, seconds: float, proc: psutil.Process, sample_s: float = 2.0) -> dict:
    proc.cpu_percent(None)
    f0, t0 = m.frames, time.monotonic()
    lane0 = m.task_lane.frame_idx if m.task_lane and m.task_lane.running else 0
    samples, paused = [], 0  # fall-lane fps per sample_s of real time; samples with the analysis paused
    while time.monotonic() - t0 < seconds:
        n0, s0 = m.frames, time.monotonic()
        time.sleep(sample_s)
        samples.append((m.frames - n0) / (time.monotonic() - s0))
        paused += bool(m.task_lane and m.task_lane.running and m.task_lane.paused)
    dt = time.monotonic() - t0
    st = m.status()
    task = st.get("task", {})
    lane1 = m.task_lane.frame_idx if m.task_lane and m.task_lane.running else 0
    return {
        "seconds": round(dt, 1),
        "fall_fps": round((m.frames - f0) / dt, 2),
        "fall_ms": st["fps"]["process_ms"],
        "task_fps": round((lane1 - lane0) / dt, 2),
        "task_ms": task.get("process_ms"),
        "task_backoff": task.get("backoff"),
        "task_threads": task.get("threads"),
        "fall_fps_min": round(min(samples), 2),
        "share_fall_fps_ge_min": round(sum(x >= m.scfg.tasks.min_fall_fps for x in samples) / len(samples), 3),
        "share_analysis_paused": round(paused / len(samples), 3),
        "cpu_percent_of_all_cores": round(proc.cpu_percent(None) / psutil.cpu_count(), 1),
        "rss_mb": round(proc.memory_info().rss / 2**20, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="data/samples/tea_normal.mp4")
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--routine", default="make_tea", help="\"\" = continuous live analysis without a routine")
    ap.add_argument("--name", default="live_merge", help="output file stem in outputs/eval (keeps earlier runs)")
    ap.add_argument("--profile", choices=["low", "balanced", "high"], help="speed profile (default: configured)")
    ap.add_argument("--task", action="append", default=[], metavar="KEY=VALUE", help="a tasks setting, e.g. imgsz=320")
    args = ap.parse_args()
    cfg = load_config()
    tasks = {k: json.loads(v) for k, v in (a.split("=", 1) for a in args.task)}
    quiet = {"alarm": {"server_sound": False, "snapshot": False}, "tasks": tasks}
    scfg = load_safety_config(cfg.path(cfg.safety_file), args.profile).updated(quiet)
    m = LiveMonitor(cfg, scfg, player=MockPlayer(), sinks=[MockSink()], speak=lambda _: None)
    proc = psutil.Process()
    if args.source.isdigit():
        m.start(int(args.source))
    else:  # looped so both phases get frames
        from hbu.live.camera import VideoFileSource

        m.start(VideoFileSource(cfg.path(args.source), loop=True))
    while "model" in m.warnings or m.frames < 3:  # pose-model warm-up
        time.sleep(0.5)
    solo = phase(m, args.seconds, proc)
    m.start_task(args.routine)
    deadline = time.monotonic() + 120  # task models (detector, hand landmarker) load on the first frames
    while m.task_lane.frame_idx < 5 and time.monotonic() < deadline:
        time.sleep(0.5)
    merged = phase(m, args.seconds, proc)
    m.stop_task()
    m.close()
    result = {"source": str(args.source), "routine": args.routine, "cpu_cores": psutil.cpu_count(),
              "task_settings": scfg.tasks.model_dump(exclude={"vlm_backends", "speak", "max_messages"}),
              "profile": scfg.performance.model_dump(), "fall_only": solo, "fall_plus_tasks": merged,
              "note": "video files are read at real-time pace; a webcam drops old frames (load shedding)"}  # fmt: skip
    out = Path(cfg.path("outputs/eval"))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    rows = [
        f"# Live pipeline frame rate ({args.source}, real models, CPU, {psutil.cpu_count()} logical cores)",
        "",
        "| phase | fall-lane fps | min (2 s) | share >= 4 fps | analysis paused | fall ms/frame | task-lane fps "
        "| task ms/frame | CPU % (all cores) | memory MB |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in (("fall lane only", solo), (f"fall lane + {args.routine or 'live analysis'}", merged)):
        rows.append(f"| {name} | {r['fall_fps']} | {r['fall_fps_min']} | {r['share_fall_fps_ge_min']:.0%} | "
                    f"{r['share_analysis_paused']:.0%} | {r['fall_ms']} | {r['task_fps']} | {r['task_ms'] or '-'} | "
                    f"{r['cpu_percent_of_all_cores']} | {r['rss_mb']} |")  # fmt: skip
    (out / f"{args.name}.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
