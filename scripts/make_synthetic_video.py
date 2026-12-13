"""Render synthetic sample videos (tea making, taking medicine) with ground-truth sidecar files.

Writes ``data/samples/<scenario>_<variant>.mp4`` and ``<scenario>_<variant>.gt.json``
(e.g. ``tea_normal``, ``medicine_double_dose``). The sidecar lets the pipeline run in
``synthetic`` perception mode and lets ``evaluate.py`` score activities and task steps.

    python scripts/make_synthetic_video.py                          # every scenario and variant
    python scripts/make_synthetic_video.py --scenario medicine      # only the medicine sessions
    python scripts/make_synthetic_video.py --scenario tea --variants normal --seed 3 --randomize
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hbu.config import load_config  # noqa: E402
from hbu.synthetic import SCENARIOS, generate_scenario  # noqa: E402
from hbu.synthetic.renderer import render_frame  # noqa: E402
from hbu.utils.logging import setup_logging, write_json  # noqa: E402
from hbu.utils.video_io import VideoWriter  # noqa: E402


def make_video(
    variant: str,
    out_dir: Path,
    fps: float,
    seed: int = 0,
    randomize: bool = False,
    width: int = 640,
    height: int = 480,
    scenario: str = "tea",
) -> tuple[Path, Path]:
    sc = generate_scenario(scenario, variant, seed=seed, fps=fps, width=width, height=height, randomize=randomize)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{scenario}_{variant}" if not randomize else f"{scenario}_{variant}_s{seed}"
    video = out_dir / f"{stem}.mp4"
    with VideoWriter(video, fps) as w:
        for f in sc.frames:
            w.write(render_frame(f, width, height))
    gt = out_dir / f"{stem}.gt.json"
    write_json(gt, sc.to_dict())
    return video, gt


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=[*SCENARIOS, "all"], default="all")
    ap.add_argument("--variants", nargs="*", help="default: every variant of the chosen scenario(s)")
    ap.add_argument("--out", default=str(cfg.path("data/samples")))
    ap.add_argument("--fps", type=float, default=cfg.video.fps_target)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--randomize", action="store_true", help="randomise layout and timing")
    args = ap.parse_args()
    setup_logging(cfg.logging.level)
    for scenario in SCENARIOS if args.scenario == "all" else [args.scenario]:
        for v in args.variants or SCENARIOS[scenario][1]:
            video, gt = make_video(v, Path(args.out), args.fps, args.seed, args.randomize, scenario=scenario)
            print(f"{scenario:>9} {v:>13}: {video}  ({gt.name})")


if __name__ == "__main__":
    main()
