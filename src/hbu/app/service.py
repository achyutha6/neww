"""Shared helpers for the API and the Streamlit UI: run an analysis, prepare demo samples."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from hbu.config import Config
from hbu.factory import build_pipeline
from hbu.pipeline import RunResult, load_run_log
from hbu.schemas import FrameContext
from hbu.synthetic import generate_scenario, sample_names, scenario_task, split_sample
from hbu.synthetic.renderer import render_frame
from hbu.utils.logging import write_json
from hbu.utils.video_io import VideoWriter


class ProcessingTimeout(RuntimeError):
    pass


def settings_overrides(
    task: str | None = None,
    prompt_mode: str | None = None,
    backends: list[str] | None = None,
    verbosity: str | None = None,
    audio: bool | None = None,
    quiet: bool | None = None,
    stride: int | None = None,
) -> dict[str, Any]:
    o: dict[str, Any] = {}
    if task is not None:
        o.setdefault("assist", {})["active_task"] = task
    if verbosity is not None:
        o.setdefault("assist", {})["verbosity"] = verbosity
    if quiet is not None:
        o.setdefault("assist", {})["quiet_mode"] = quiet
    if audio is not None:
        o.setdefault("assist", {}).setdefault("modalities", {})["audio"] = audio
    if prompt_mode is not None:
        o.setdefault("vlm", {})["prompt_mode"] = prompt_mode
    if backends is not None:
        o.setdefault("vlm", {})["backends"] = backends
    if stride is not None:
        o.setdefault("perception", {})["detect_stride"] = stride
    return o


def analyze_video(
    cfg: Config,
    source: str | Path,
    run_dir: Path,
    progress: Callable[[int, int, FrameContext], None] | None = None,
    max_seconds: float | None = None,
) -> tuple[RunResult, dict[str, Any]]:
    """Run the full pipeline on a video; returns the result and the parsed log."""
    deadline = time.monotonic() + max_seconds if max_seconds else None

    def _progress(n: int, total: int, ctx: FrameContext) -> None:
        if deadline and time.monotonic() > deadline:
            raise ProcessingTimeout(f"processing exceeded {max_seconds:.0f} s")
        if progress:
            progress(n, total, ctx)

    pipe = build_pipeline(cfg)
    try:
        result = pipe.run(str(source), run_dir, progress=_progress)
    finally:
        pipe.close()
    return result, load_run_log(result.log_path)


def ensure_samples(cfg: Config, names: tuple[str, ...] | None = None) -> dict[str, Path]:
    """Render the synthetic sample videos (+ ground-truth sidecars) if they are missing.

    Names are ``<scenario>_<variant>`` (``tea_normal``, ``medicine_double_dose``); a bare tea
    variant (``normal``) is accepted too. Returns ``{name: video path}``.
    """
    out_dir = cfg.path("data/samples")
    out: dict[str, Path] = {}
    for name in names if names is not None else tuple(sample_names()):
        scenario, variant = split_sample(name)
        video = out_dir / f"{scenario}_{variant}.mp4"
        gt = out_dir / f"{scenario}_{variant}.gt.json"
        if not (video.is_file() and gt.is_file()):
            sc = generate_scenario(scenario, variant, fps=cfg.video.fps_target)
            with VideoWriter(video, cfg.video.fps_target) as w:
                for f in sc.frames:
                    w.write(render_frame(f, sc.width, sc.height))
            write_json(gt, sc.to_dict())
        out[name] = video
    return out


def sample_task(name: str) -> str:
    """The task routine a bundled sample demonstrates (its label overrides depend on it)."""
    return scenario_task(split_sample(name)[0])
