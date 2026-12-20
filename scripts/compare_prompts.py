"""Adaptive vs static prompt on the same keyframes, side by side.

    python scripts/compare_prompts.py                       # synthetic tea session (normal)
    python scripts/compare_prompts.py --variant out_of_order --vlm anthropic mock

At every VLM trigger both prompts are sent to the same backend with the same
keyframes. Writes outputs/prompt_comparison.csv with prompt length, latency,
response and, when a ground-truth label exists, whether each answer names it.
With only the mock backend available the responses are placeholders, which the
CSV marks in the 'backend' column.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hbu.config import load_config  # noqa: E402
from hbu.factory import build_stages  # noqa: E402
from hbu.pipeline import Pipeline  # noqa: E402
from hbu.schemas import SemanticResult  # noqa: E402
from hbu.synthetic import VARIANTS, generate_tea_scenario  # noqa: E402
from hbu.synthetic.renderer import render_frame  # noqa: E402
from hbu.utils.logging import setup_logging  # noqa: E402
from hbu.vlm.vlm_engine import VLMEngine  # noqa: E402


def keyword_match(text: str, label: str | None) -> bool | None:
    if not label:
        return None
    words = {label.lower(), label.replace("_", " ").lower(), label.split("_")[0].lower()}
    return any(w in text.lower() for w in words)


def run(variant: str, backends: list[str] | None, out_csv: Path) -> list[dict[str, Any]]:
    # tea sessions run with the tea routine (the app default is no routine since C1)
    overrides: dict[str, Any] = {
        "vlm": {"async_mode": False},
        "assist": {"modalities": {"audio": False}, "active_task": "make_tea"},
    }
    if backends:
        overrides["vlm"]["backends"] = backends
    cfg = load_config(overrides=overrides)
    sc = generate_tea_scenario(variant, fps=cfg.video.fps_target)
    stages = build_stages(cfg, scenario=sc)
    engine = next(s for s in stages if isinstance(s, VLMEngine))
    rows: list[dict[str, Any]] = []
    original_call = engine._call

    def comparing_call(images, prompt, meta) -> SemanticResult:
        adaptive = original_call(images, prompt, meta)
        static_prompt = engine.builder.build_static()
        static = original_call(images, static_prompt, meta)
        gt = meta.get("gt_activity")
        for kind, p, r in (("adaptive", prompt, adaptive), ("static", static_prompt, static)):
            answer = f"{r.activity or ''} {r.text}"
            rows.append(
                {
                    "frame": meta["frame_idx"],
                    "time_s": meta["timestamp"],
                    "trigger": meta["trigger"],
                    "prompt": kind,
                    "template": p.template,
                    "prompt_chars": len(p.text),
                    "approx_tokens": p.approx_tokens,
                    "latency_ms": round(r.latency_ms, 1),
                    "backend": r.backend,
                    "activity_answer": r.activity,
                    "response": r.text,
                    "gt_activity": gt,
                    "keyword_match": keyword_match(answer, gt),
                }
            )
        return adaptive

    engine._call = comparing_call  # type: ignore[method-assign]
    pipe = Pipeline(cfg, stages)
    pipe.start(None, None)
    try:
        for f in sc.frames:
            pipe.process_frame(render_frame(f, sc.width, sc.height), f.frame_idx, f.timestamp)
        pipe.finish()
    finally:
        pipe.close()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        if rows:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="normal", choices=VARIANTS)
    ap.add_argument("--vlm", nargs="*", default=None, help="backend chain (default from config)")
    ap.add_argument("--out", default="outputs/prompt_comparison.csv")
    args = ap.parse_args()
    setup_logging("WARNING")
    rows = run(args.variant, args.vlm, Path(args.out))
    for kind in ("adaptive", "static"):
        sub = [r for r in rows if r["prompt"] == kind]
        if not sub:
            continue
        scored = [r for r in sub if r["keyword_match"] is not None]
        acc = sum(bool(r["keyword_match"]) for r in scored) / len(scored) if scored else float("nan")
        print(
            f"{kind:>8}: {len(sub)} calls, mean {sum(r['approx_tokens'] for r in sub) / len(sub):.0f} tokens, "
            f"backend(s) {sorted({r['backend'] for r in sub})}, keyword match {acc:.2f}"
        )
    if rows and all(r["backend"] == "mock" for r in rows):
        print(
            "NOTE: only the offline mock backend answered. It echoes the recogniser's hypothesis from the\n"
            "prompt, so 'keyword match' here measures the recogniser, not a VLM. Set ANTHROPIC_API_KEY or\n"
            "use --vlm local_hf mock for a real comparison."
        )
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
