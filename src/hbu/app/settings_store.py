"""The client's own settings: ``configs/safety.local.yaml`` (camera, names, timers,
system-check results) and ``configs/client_state.local.json`` (first-run wizard done,
auto-start asked). The installer never overwrites these files.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from hbu.config import Config, _deep_merge
from hbu.safety.config import local_settings_path


# ---------------------------------------------------------------------- local settings
def local_settings(cfg: Config) -> dict[str, Any]:
    p = local_settings_path(cfg.path(cfg.safety_file))
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.is_file() else {}


def save_local_settings(cfg: Config, updates: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge ``updates`` into configs/safety.local.yaml (validated before writing)."""
    from hbu.config import load_yaml
    from hbu.safety.config import SafetyCfg

    data = _deep_merge(local_settings(cfg), updates)
    SafetyCfg.model_validate(_deep_merge(load_yaml(cfg.path(cfg.safety_file)) or {}, data))  # raises if invalid
    p = local_settings_path(cfg.path(cfg.safety_file))
    p.write_text("# Your settings (setup wizard). Overrides configs/safety.yaml; kept on updates.\n"
                 + yaml.safe_dump(data, sort_keys=True), encoding="utf-8")  # fmt: skip
    return data


def validate_timers(check_in: float, pre_alarm: float, alarm: float) -> str | None:
    if not 0 < check_in < pre_alarm < alarm:
        return "The times must increase: check-in < warning < alarm (all above 0 s)."
    if alarm > 600:
        return "The alarm must come within 10 minutes of a fall."
    return None


# ---------------------------------------------------------------------- client state
def state_path(cfg: Config) -> Path:
    return cfg.path("configs/client_state.local.json")


def client_state(cfg: Config) -> dict[str, Any]:
    p = state_path(cfg)
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    except json.JSONDecodeError:
        return {}


def save_client_state(cfg: Config, **updates: Any) -> dict[str, Any]:
    state = {**client_state(cfg), **updates}
    state_path(cfg).write_text(json.dumps(state, indent=1), encoding="utf-8")
    return state


# ---------------------------------------------------------------------- auto-start at login
def startup_shortcut() -> Path:
    return Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs/Startup/HBU Fall Monitor.lnk"


def set_autostart(enabled: bool, target: str | Path, workdir: str | Path, args: str = "") -> bool:
    """Create or remove the Startup-folder shortcut (per user). Returns True on success."""
    link = startup_shortcut()
    if not enabled:
        link.unlink(missing_ok=True)
        return True
    if sys.platform != "win32":
        return False
    script = (
        "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:HBU_LNK);"
        "$s.TargetPath=$env:HBU_TARGET;$s.Arguments=$env:HBU_ARGS;$s.WorkingDirectory=$env:HBU_WD;$s.Save()"
    )
    env = {**os.environ, "HBU_LNK": str(link), "HBU_TARGET": str(target), "HBU_ARGS": args, "HBU_WD": str(workdir)}
    r = subprocess.run(["powershell", "-NoProfile", "-Command", script], env=env, capture_output=True, timeout=30,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # fmt: skip
    return r.returncode == 0 and link.is_file()
