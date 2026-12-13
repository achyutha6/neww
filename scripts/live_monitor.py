"""Live fall monitor: webcam (or a video file) -> alarm on this computer (siren, voice, screen).

    python scripts/live_monitor.py                         # webcam 0 (DirectShow)
    python scripts/live_monitor.py --source clip.mp4 --time-scale 10   # test: clock x10
    python scripts/live_monitor.py --source synthetic:fall_still --time-scale 10

It also serves the API on http://127.0.0.1:8000 (open /live/page in a browser, or the
"Live Monitor" tab of the UI). Console keys: c or Space = I am OK, t = test alarm,
q = quit. Raising both arms for about 2 s also cancels.

An assistive aid, not a medical device: it can miss falls or raise false alarms, needs the
whole body in view, and needs the consent of anyone filmed. No video is recorded.
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hbu.config import load_config  # noqa: E402
from hbu.live.monitor import DISCLAIMER, LiveMonitor  # noqa: E402
from hbu.safety.config import safety_config  # noqa: E402
from hbu.utils.logging import setup_logging  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="webcam index, video file, or synthetic:<scenario>")
    ap.add_argument("--time-scale", type=float, default=1.0, help="video files only: accelerate the clock (test)")
    ap.add_argument("--name", help="person name for alerts (default: configs/safety.yaml)")
    ap.add_argument("--room", help="room / camera name for alerts")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000, help="API port; 0 = no API / browser page")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds (0 = until q)")
    ap.add_argument("--no-sound", action="store_true", help="no siren or voice on this computer")
    return ap.parse_args()


def port_free(host: str, port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex((host, port)) != 0


def serve(app, host: str, port: int) -> None:
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    threading.Thread(target=server.run, name="api", daemon=True).start()


def read_key() -> str | None:
    try:
        import msvcrt
    except ImportError:  # not Windows: no console keys (use the browser page)
        return None
    if msvcrt.kbhit():
        return msvcrt.getwch().lower()
    return None


def main() -> int:
    args = parse_args()
    cfg = load_config()
    setup_logging(cfg.logging.level)
    scfg = safety_config(cfg)
    overrides = {"alerts": {k: v for k, v in (("person_name", args.name), ("camera_name", args.room)) if v}}
    if args.no_sound:
        overrides["alarm"] = {"server_sound": False}
    scfg = scfg.updated(overrides)
    monitor = LiveMonitor(cfg, scfg)
    if args.port:
        if not port_free(args.host, args.port):
            print(f"Port {args.port} is in use (is run_local running?). Use its UI tab 'Live Monitor', or --port 8010.")
            return 2
        from hbu.app.api import create_app

        serve(create_app(cfg, live=monitor), args.host, args.port)
        print(f"Live page: http://{args.host}:{args.port}/live/page")
    print(DISCLAIMER)
    try:
        monitor.start(args.source, args.time_scale)
    except (ValueError, FileNotFoundError) as exc:
        print(f"Cannot start: {exc}")
        return 2
    key = scfg.live.cancel_key.lower()
    print(f"Monitoring {monitor.source_name}. Keys: {key} or Space = I am OK, t = test alarm, q = quit.")
    print(f"Alert log: {monitor.alerts_dir / 'alerts.jsonl'}")
    seen, started = 0, time.monotonic()
    try:
        while True:
            k = read_key()
            if k in (key, " "):
                monitor.cancel("keyboard")
            elif k == "t":
                monitor.test_alarm()
            elif k == "q":
                break
            for e in list(monitor.log):
                if e["n"] > seen:
                    seen = e["n"]
                    print(f"[{e['time']}] t={e['t']:7.1f}s {e['kind']:8s} {e.get('state', '')} {e['text']}")
            if args.duration and time.monotonic() - started >= args.duration:
                break
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        s = monitor.status()
        print(f"Stopped. Final state: {s['state']}; alerts raised: {len(monitor.alerts.sent)}")
        monitor.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
