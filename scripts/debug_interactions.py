"""Print a timeline of interaction start/change/end events and save a per-frame CSV.

    python scripts/debug_interactions.py --source data/samples/tea_normal.mp4
    python scripts/debug_interactions.py --synthetic normal          # no video needed

CSV columns: frame, timestamp, person, hand, object_id, object, relation, confidence.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hbu.config import load_config  # noqa: E402
from hbu.factory import build_pipeline  # noqa: E402
from hbu.synthetic import generate_tea_scenario  # noqa: E402
from hbu.utils.logging import setup_logging  # noqa: E402


def run(source: str | None, synthetic: str | None, out_csv: Path, max_frames: int = 0) -> list[str]:
    cfg = load_config(
        overrides={
            "video": {"max_frames": max_frames},
            "vlm": {"backends": ["mock"]},
            "assist": {"tts_engines": ["silent"]},
        }
    )
    timeline: list[str] = []
    rows: list[list[object]] = []
    if synthetic:
        sc = generate_tea_scenario(synthetic, fps=cfg.video.fps_target)
        pipe = build_pipeline(cfg, scenario=sc, annotate=False)
        pipe.start(None, None)
        frames = [(f.frame_idx, f.timestamp) for f in sc.frames]
        if max_frames:
            frames = frames[:max_frames]
        contexts = (pipe.process_frame(None, i, t, (sc.width, sc.height)) for i, t in frames)
    else:
        pipe = build_pipeline(cfg, annotate=False)
        from hbu.utils.video_io import iter_frames

        pipe.start(source, None)
        contexts = (
            pipe.process_frame(p.frame, p.frame_idx, p.timestamp)
            for p in iter_frames(source, cfg.video.fps_target, cfg.video.resize_width, max_frames)
        )
    try:
        for ctx in contexts:
            for e in ctx.interaction_events:
                it = e.interaction
                change = f" (was {e.previous_relation})" if e.previous_relation else ""
                line = (
                    f"{ctx.timestamp:6.2f}s f{ctx.frame_idx:<5} {e.kind:<8} {it.hand_side or '?':>5} hand "
                    f"{it.relation:<11} {it.object_label}#{it.object_id}{change}"
                )
                timeline.append(line)
                print(line)
            for it in ctx.interactions:
                rows.append(
                    [
                        ctx.frame_idx,
                        round(ctx.timestamp, 3),
                        it.person_id,
                        it.hand_side,
                        it.object_id,
                        it.object_label,
                        it.relation,
                        round(it.confidence, 3),
                    ]
                )
    finally:
        pipe.close()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "timestamp", "person", "hand", "object_id", "object", "relation", "confidence"])
        w.writerows(rows)
    print(f"\n{len(timeline)} events; {len(rows)} interaction rows -> {out_csv}")
    return timeline


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=None)
    ap.add_argument("--synthetic", default=None, help="tea scenario variant (uses simulated perception)")
    ap.add_argument("--out", default="outputs/interactions.csv")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()
    if not args.source and not args.synthetic:
        ap.error("give --source or --synthetic")
    setup_logging("WARNING")
    run(args.source, args.synthetic, Path(args.out), args.max_frames)


if __name__ == "__main__":
    main()
