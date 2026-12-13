"""Post-install self-check (offline): run by the installer, or by hand from the install folder.

    python scripts/self_check.py [--quick]

1. Imports and versions; the GUI build of OpenCV must not be installed.
2. Model files present; configuration valid.
3. A SYNTHETIC fall without recovery through the live monitor (fake clock): exactly one
   alarm alert at the configured time; a hard negative (quick sit) gives none.
4. The siren WAV is generated.
5. (unless --quick) The pose model runs on a blank frame without internet access.
Exit code 0 = all passed.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("YOLO_OFFLINE", "1")

MODULES = ["numpy", "cv2", "torch", "torchvision", "ultralytics", "mediapipe", "sklearn", "streamlit", "fastapi",
           "uvicorn", "pyttsx3", "yaml", "pydantic", "hbu"]  # fmt: skip
MODELS = ["yolov8n.pt", "yolov8n-pose.pt", "hand_landmarker.task", "activity_clf.joblib", "body_action_clf.joblib"]


def check(name: str, fn) -> bool:
    t = time.perf_counter()
    try:
        detail = fn()
    except Exception as exc:  # report every failure, keep checking
        print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        return False
    print(f"OK   {name}{': ' + detail if detail else ''} ({time.perf_counter() - t:.1f} s)")
    return True


def imports() -> str:
    for m in MODULES:
        importlib.import_module(m)
    gui = [d for d in ("opencv-python", "opencv-contrib-python") if _installed(d)]
    if gui:
        raise RuntimeError(f"GUI OpenCV installed ({', '.join(gui)}); only opencv-python-headless is allowed")
    import torch

    return f"python {sys.version.split()[0]}, torch {torch.__version__} (CUDA {torch.cuda.is_available()})"


def _installed(dist: str) -> bool:
    try:
        md.version(dist)
        return True
    except md.PackageNotFoundError:
        return False


def models() -> str:
    missing = [m for m in MODELS if not (ROOT / "models" / m).is_file()]
    if missing:
        raise FileNotFoundError(f"missing models: {missing}")
    return f"{len(MODELS)} files"


def config() -> str:
    from hbu.config import load_config
    from hbu.safety.config import safety_config

    s = safety_config(load_config())
    tl = s.fall.timeline
    return f"timers {tl.check_in_s:g}/{tl.pre_alarm_s:g}/{tl.alarm_s:g} s"


def synthetic_fall() -> str:
    from hbu.config import load_config
    from hbu.safety.config import safety_config
    from hbu.safety.fall_eval import SAMPLES, expected_alarm_t, run_frames
    from hbu.synthetic.skeleton import scenario

    cfg = load_config()
    overrides = {"alerts": {"dir": str(ROOT / "outputs" / "self_check")}, "alarm": {"snapshot": False}}
    scfg = safety_config(cfg).updated(overrides)
    r = run_frames(cfg, scfg, scenario("fall_moving", 5))
    exp = expected_alarm_t(SAMPLES["fall_no_recovery"], scfg)
    if r["alerts"] != ["alarm"] or r["alarm_t"] is None or abs(r["alarm_t"] - exp) > 1.5:
        raise RuntimeError(f"alarm at {r['alarm_t']} (expected {exp}), alerts {r['alerts']}")
    neg = run_frames(cfg, scfg, scenario("sit_quick", 5))
    if neg["alarm_t"] is not None:
        raise RuntimeError("false alarm on a quick sit")
    return f"SYNTHETIC alarm at {r['alarm_t']:.1f} s (due {exp:.1f} s); quick sit: no alarm"


def siren() -> str:
    from hbu.alerts.siren import siren_wav

    return f"{len(siren_wav()) // 1024} KB"


def pose_model() -> str:
    import numpy as np

    from hbu.config import load_config
    from hbu.pose.estimator import YoloPoseEstimator

    est = YoloPoseEstimator(load_config().updated({"perception": {"imgsz": 320}}))
    est.estimate(np.zeros((480, 640, 3), np.uint8))
    return "YOLOv8n-pose runs"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip the pose-model run")
    args = ap.parse_args()
    steps = [("imports", imports), ("models", models), ("configuration", config), ("fall logic", synthetic_fall),
             ("siren", siren)]  # fmt: skip
    if not args.quick:
        steps.append(("pose model (offline)", pose_model))
    ok = all([check(n, f) for n, f in steps])
    print("SELF-CHECK PASSED" if ok else "SELF-CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
