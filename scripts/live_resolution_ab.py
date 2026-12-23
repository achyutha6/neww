"""A/B test of live object-scan settings on the real webcam: the current setting (profile "low": COCO 320 px,
YOLOE 416 px, no scene scan) against experiment files (default: the scene scan, and the scans at 640 px).

    python scripts/live_resolution_ab.py [--runs 2] [--seconds 90]
                                         [--experiments a.yaml,b.yaml]   # default: scene_scan, live_640

Runs the full live monitor (fall lane, both object scans, behaviour layer; no web server) on camera 0,
alternating the variants, and samples every 2 s: fall-monitor frames/s, object scans per minute and ms per
scan, CPU and RAM of this process, and the "visible" / "possibly" objects. Refuses to run on battery power (the
CPU is slowed down there). The camera must be free: stop any running HBU first. Nothing is recorded or changed;
results go to outputs/eval/live_resolution_ab.json and .md.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import psutil  # noqa: E402

from hbu.alerts import MockPlayer, MockSink  # noqa: E402
from hbu.config import _deep_merge, load_config, load_yaml  # noqa: E402
from hbu.live.camera import CameraSource  # noqa: E402
from hbu.live.monitor import LiveMonitor  # noqa: E402
from hbu.safety.config import safety_config  # noqa: E402


def hbu_running(port: int = 8000) -> bool:
    """Another HBU answering (it holds the camera): the test must not compete with it."""
    import urllib.request

    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
        return True
    except OSError:
        return False


def on_battery() -> bool:
    b = psutil.sensors_battery()
    return b is not None and not b.power_plugged


def one_run(cfg, scfg, seconds: float, proc: psutil.Process) -> dict:
    lv = scfg.live
    m = LiveMonitor(cfg, scfg, player=MockPlayer(), sinks=[MockSink()], speak=lambda _: None)
    m.start(CameraSource(lv.camera_index, lv.camera_backend, lv.frame_width, lv.frame_height, lv.camera_warmup_frames))
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline and not (m._scanner and m._scanner.scan_ms and
                                               (m._ov_scanner is None or m._ov_scanner.scan_ms)):  # fmt: skip
        time.sleep(1)  # models loaded and the first scans done
    time.sleep(12)  # past the first fall-gate window
    proc.cpu_percent(None)
    sc0 = len(m._scanner.scan_ms) if m._scanner else 0
    ov0 = len(m._ov_scanner.scan_ms) if m._ov_scanner else 0
    scans0 = (m._scanner.last_scan, len(m._scanner.scan_ms))
    samples, rss, visible, possibly, gate_closed = [], [], Counter(), Counter(), 0
    t0 = time.monotonic()
    n_scans = 0
    last_scan = scans0[0]
    while time.monotonic() - t0 < seconds:
        f0, s0 = m.frames, time.monotonic()
        time.sleep(2.0)
        samples.append((m.frames - f0) / (time.monotonic() - s0))
        rss.append(proc.memory_info().rss / 2**20)
        st = m.status()
        visible.update(i["label"] for i in st.get("around", []))
        possibly.update(st.get("possibly", []))
        gate_closed += bool(st.get("behaviour", {}).get("scan", {}).get("paused"))
        if m._scanner and m._scanner.last_scan != last_scan:
            n_scans += 1
            last_scan = m._scanner.last_scan
    dt = time.monotonic() - t0
    cpu = proc.cpu_percent(None) / psutil.cpu_count()
    coco_ms = list(m._scanner.scan_ms)[-max(1, len(m._scanner.scan_ms) - sc0):] if m._scanner else []
    ov_ms = list(m._ov_scanner.scan_ms)[-max(1, len(m._ov_scanner.scan_ms) - ov0):] if m._ov_scanner else []
    proc_ms = m.status()["fps"].get("process_ms")
    m.close()
    return {
        "seconds": round(dt, 1),
        "fall_fps_median": round(statistics.median(samples), 2),
        "fall_fps_min": round(min(samples), 2),
        "share_ge_4": round(sum(x >= 4 for x in samples) / len(samples), 3),
        "fall_process_ms": proc_ms,
        "coco_scan_ms": round(statistics.mean(coco_ms)) if coco_ms else None,
        "extra_scan_ms": round(statistics.mean(ov_ms)) if ov_ms else None,
        "coco_scans_per_min": round(n_scans / dt * 60, 1),
        "scan_paused_samples": gate_closed,
        "cpu_percent_all_cores": round(cpu, 1),
        "ram_mb_max": round(max(rss)),
        "visible_objects": visible.most_common(10),
        "possibly_objects": possibly.most_common(10),
        "samples": len(samples),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=90.0)
    ap.add_argument("--experiments", default="configs/experiments/scene_scan.yaml,configs/experiments/live_640.yaml")
    args = ap.parse_args()
    if on_battery():
        print("On battery power: no performance test (the CPU is slowed down). Plug in and run again.")
        return 2
    if hbu_running():
        print("An HBU is running on port 8000 (it uses the camera): stop it first. Nothing was started.")
        return 3
    cfg = load_config()
    base = safety_config(cfg).updated({"alarm": {"server_sound": False, "snapshot": False}})
    variants = [("base", base)] + [(Path(e).stem, base.updated(_deep_merge({}, load_yaml(cfg.path(e)) or {})))
                                   for e in args.experiments.split(",") if e]  # fmt: skip
    proc = psutil.Process()
    results: dict = {"experiments": args.experiments, "runs": []}
    for i in range(args.runs):
        for name, scfg in variants:
            b = scfg.behaviour
            print(f"run {i + 1} {name}: COCO {b.scan_imgsz} px, extra {b.open_vocab_imgsz} px, scene scan "
                  f"{b.scene_scan} ...", flush=True)
            r = one_run(cfg, scfg, args.seconds, proc)
            r.update({"run": i + 1, "variant": name, "coco_imgsz": b.scan_imgsz, "extra_imgsz": b.open_vocab_imgsz,
                      "scene_scan": b.scene_scan})
            results["runs"].append(r)
            keys = ("fall_fps_median", "fall_fps_min", "share_ge_4", "coco_scan_ms", "extra_scan_ms",
                    "cpu_percent_all_cores", "ram_mb_max")
            print("   ", {k: r[k] for k in keys}, flush=True)
    out = cfg.path("outputs/eval")
    out.mkdir(parents=True, exist_ok=True)
    (out / "live_resolution_ab.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    rows = ["| run | variant | COCO / extra px | fall fps median (min) | share >= 4 fps | scan ms COCO / extra | "
            "CPU % | RAM MB | visible objects |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in results["runs"]:
        rows.append(f"| {r['run']} | {r['variant']} | {r['coco_imgsz']} / {r['extra_imgsz']} | {r['fall_fps_median']} "
                    f"({r['fall_fps_min']}) | {r['share_ge_4']:.0%} | {r['coco_scan_ms']} / {r['extra_scan_ms']} | "
                    f"{r['cpu_percent_all_cores']} | {r['ram_mb_max']} | "
                    f"{', '.join(k for k, _ in r['visible_objects'][:6]) or '-'} |")  # fmt: skip
    (out / "live_resolution_ab.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
