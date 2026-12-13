"""Real-camera stability test: the live monitor on a webcam, unattended, for N minutes.

    python scripts/stability_test.py [--minutes 5] [--camera 0]

Reports only processing FPS, CPU and memory growth (after the pose-model warm-up). No
sound, nothing recorded; results go to outputs/eval/stability.{json,md}.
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
from hbu.safety.config import safety_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--every", type=float, default=10.0, help="sampling interval (s)")
    ap.add_argument("--routine", default="", help="also run this task routine on the same frames (e.g. make_tea)")
    args = ap.parse_args()
    cfg = load_config()
    scfg = safety_config(cfg).updated({"alarm": {"server_sound": False, "snapshot": False}})
    sink = MockSink()
    m = LiveMonitor(cfg, scfg, player=MockPlayer(), sinks=[sink], speak=lambda _: None)
    proc = psutil.Process()
    m.start(args.camera)
    while "model" in m.warnings or m.frames == 0:  # wait for the pose model
        time.sleep(0.5)
    if args.routine:
        m.start_task(args.routine)
        deadline = time.monotonic() + 120
        while m.task_lane.frame_idx < 5 and time.monotonic() < deadline:  # task models load on first frames
            time.sleep(0.5)
    proc.cpu_percent(None)
    t0, f0 = time.monotonic(), m.frames
    samples = []
    last_t, last_f = t0, f0
    while time.monotonic() - t0 < args.minutes * 60:
        time.sleep(args.every)
        now, frames = time.monotonic(), m.frames
        samples.append({
            "t_s": round(now - t0, 1),
            "fps": round((frames - last_f) / (now - last_t), 2),
            "cpu_percent": round(proc.cpu_percent(None) / psutil.cpu_count(), 1),
            "rss_mb": round(proc.memory_info().rss / 2**20, 1),
            "camera": m.status()["camera"],
            "task_fps": (m.status().get("task") or {}).get("fps"),
        })  # fmt: skip
        last_t, last_f = now, frames
    s = m.status()
    m.close()
    fps = [x["fps"] for x in samples]
    rss = [x["rss_mb"] for x in samples]
    cpu = [x["cpu_percent"] for x in samples]
    result = {
        "minutes": args.minutes,
        "fps_mean": round(sum(fps) / len(fps), 2),
        "fps_min": min(fps),
        "cpu_mean_percent_of_all_cores": round(sum(cpu) / len(cpu), 1),
        "cpu_cores": psutil.cpu_count(),
        "rss_first_mb": rss[0],
        "rss_last_mb": rss[-1],
        "rss_growth_mb": round(rss[-1] - rss[0], 1),
        "frames_dropped": s["fps"]["dropped"],
        "camera_reconnects": sum(1 for x in samples if x["camera"] != "ok"),
        "routine": args.routine or None,
        "task_fps_mean": round(sum(x["task_fps"] or 0 for x in samples) / len(samples), 2) if args.routine else None,
        "samples": samples,
    }
    out = cfg.path("outputs/eval")
    out.mkdir(parents=True, exist_ok=True)
    (out / "stability.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    md = [
        f"# Live monitor stability (camera {args.camera}, {args.minutes:g} min unattended, REAL camera)",
        "",
        "| FPS mean | FPS min | CPU mean (% of all cores) | memory first -> last (MB) | growth (MB) |",
        "|---|---|---|---|---|",
        f"| {result['fps_mean']} | {result['fps_min']} | {result['cpu_mean_percent_of_all_cores']} | "
        f"{rss[0]} -> {rss[-1]} | {result['rss_growth_mb']} |",
    ]
    if args.routine:
        task_line = f"Task routine on the same frames: {args.routine}; task-lane fps mean {result['task_fps_mean']}."
        md += ["", task_line]
    (out / "stability.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
