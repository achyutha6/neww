"""Run the full pipeline on a video, webcam index or image folder.

    python scripts/run_video.py --source data/samples/tea_normal.mp4
    python scripts/run_video.py --source data/samples/medicine_double_dose.mp4   # routine picked from the sample
    python scripts/run_video.py --source 0 --max-frames 300 --task take_medicine_reminder   # webcam
    python scripts/run_video.py --source my.mp4 --perception real --device cpu --imgsz 480

Outputs ``<out>/annotated.mp4`` and ``<out>/log.json`` (plus ``vlm_log.jsonl``
and spoken-feedback audio files when enabled).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hbu.config import load_config  # noqa: E402
from hbu.factory import build_pipeline  # noqa: E402
from hbu.perception.stage import sidecar_path  # noqa: E402
from hbu.synthetic import SCENARIOS, scenario_task  # noqa: E402
from hbu.utils.logging import setup_logging  # noqa: E402


def sample_routine(source: str) -> str | None:
    """The routine a synthetic sample demonstrates, read from its ``.gt.json`` sidecar (None otherwise).

    A medicine sample must run with the medicine routine: its label overrides turn the
    detector's "bottle" into the pill bottle (with the tea routine it would be a kettle).
    """
    gt = sidecar_path(source) if not source.isdigit() else None
    if gt is None or not gt.is_file():
        return None
    with open(gt, encoding="utf-8") as fh:
        scenario = json.load(fh)["meta"].get("scenario", "tea")
    return scenario_task(scenario) if scenario in SCENARIOS else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video path, webcam index or image folder")
    ap.add_argument("--out", default=None, help="run directory (default outputs/<source name>)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--perception", choices=["auto", "real", "synthetic"], default=None)
    ap.add_argument("--device", default=None, help="auto | cpu | cuda:0")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--stride", type=int, default=None, help="run the detector every N frames")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--task", default=None, help="task routine id ('' to disable)")
    ap.add_argument("--vlm", nargs="*", default=None, help="VLM backend chain, e.g. mock")
    ap.add_argument("--prompt-mode", choices=["adaptive", "static"], default=None)
    ap.add_argument("--no-audio", action="store_true")
    args = ap.parse_args()

    overrides: dict = {}

    def put(section: str, key: str, value: object) -> None:
        if value is not None:
            overrides.setdefault(section, {})[key] = value

    put("perception", "mode", args.perception)
    put("perception", "device", args.device)
    put("perception", "imgsz", args.imgsz)
    put("perception", "detect_stride", args.stride)
    put("video", "max_frames", args.max_frames)
    put("assist", "active_task", args.task if args.task is not None else sample_routine(args.source))
    put("vlm", "backends", args.vlm)
    put("vlm", "prompt_mode", args.prompt_mode)
    if args.no_audio:
        overrides.setdefault("assist", {}).setdefault("modalities", {})["audio"] = False

    cfg = load_config(args.config, overrides=overrides)
    setup_logging(cfg.logging.level)
    source: str | int = int(args.source) if args.source.isdigit() else args.source
    name = "webcam" if isinstance(source, int) else Path(str(source)).stem
    out = Path(args.out) if args.out else cfg.path(cfg.output.dir) / name

    pipeline = build_pipeline(cfg)
    try:
        result = pipeline.run(source, out)
    finally:
        pipeline.close()
    t = result.timing
    print(f"\nFrames: {result.frames}   average FPS: {t['fps']}")
    print("Per-stage latency (ms):")
    for stage, s in t["stages"].items():
        print(f"  {stage:<12} mean {s['mean_ms']:8.2f}   p95 {s['p95_ms']:8.2f}")
    print(f"\nAnnotated video: {result.video_path}\nLog: {result.log_path}")
    if result.summary:
        print(json.dumps(result.summary, indent=1)[:3000])


if __name__ == "__main__":
    main()
