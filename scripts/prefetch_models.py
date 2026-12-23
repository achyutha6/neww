"""Download the detector, pose (yolov8n-pose), extra-object (YOLOE prompt-free) and hand-landmark weights
into models/ (used at build time; the installed app never downloads).

python scripts/prefetch_models.py [--vlm]     # --vlm also caches the local SmolVLM weights
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hbu.config import load_config  # noqa: E402
from hbu.perception.detector_tracker import _ensure_weights  # noqa: E402
from hbu.perception.hand_pose import MediaPipeHandEstimator  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vlm", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    ok = True
    try:
        print("detector:", _ensure_weights(cfg.detector.model, cfg.path(cfg.detector.weights_dir)))
    except Exception as exc:
        print("detector weights failed:", exc)
        ok = False
    try:
        print("photo/video detector:", _ensure_weights(cfg.detector.offline_model, cfg.path(cfg.detector.weights_dir)))
    except Exception as exc:
        print("photo/video detector weights failed:", exc)
        ok = False
    try:
        print("extra objects:", _ensure_weights(cfg.detector.open_vocab.live_model, cfg.path(cfg.detector.weights_dir)))
    except Exception as exc:
        print("extra-object weights failed:", exc)
        ok = False
    try:
        print("pose:", _ensure_weights(cfg.pose.model, cfg.path(cfg.detector.weights_dir)))
    except Exception as exc:
        print("pose weights failed:", exc)
        ok = False
    try:
        est = MediaPipeHandEstimator(cfg.hands, cfg.path(cfg.hands.model_path))
        est._ensure_model()
        print("hands:", cfg.path(cfg.hands.model_path))
    except Exception as exc:
        print("hand model failed:", exc)
        ok = False
    if args.vlm:
        try:
            from hbu.vlm.backends import LocalHFBackend

            LocalHFBackend(cfg.vlm.local_hf, "cpu", str(cfg.path("models/hf")))._load()
            print("local VLM cached:", cfg.vlm.local_hf.model)
        except Exception as exc:
            print("local VLM failed:", exc)
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
