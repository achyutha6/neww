"""The transfer zip for another laptop: what goes in and, above all, what never does."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_transfer_zip", ROOT / "scripts" / "make_transfer_zip.py")
mtz = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mtz)


@pytest.mark.parametrize(
    "rel",
    ["START_HBU.cmd", "src/hbu/live/monitor.py", "src/hbu/app/web/index.html", "configs/safety.yaml",
     "models/yolov8n.pt", ".env.example", "installer/requirements-lock.txt", "frontend/src/App.tsx",
     "docs/client/USER_GUIDE.md", "data/samples/tea_normal.mp4"],
)  # fmt: skip
def test_project_files_are_included(rel):
    assert mtz.include(rel)


@pytest.mark.parametrize(
    "rel",
    [".env", ".env.local", "configs/safety.local.yaml", "configs/client_state.local.json",
     "outputs/alerts/alerts.jsonl", "outputs/alerts/snapshots/alarm.jpg", "outputs/records/activity_2026-12-12.json",
     ".venv/Scripts/python.exe", ".venv.broken_20261213/x.py", "archive/merge_backup/x.py", "dist/HBU_Setup.exe",
     "build/wheelhouse/torch.whl", "frontend/node_modules/react/index.js", "src/hbu/__pycache__/x.pyc",
     "hbu-assistive1/README.md"],
)  # fmt: skip
def test_secrets_personal_data_and_build_output_are_excluded(rel):
    assert not mtz.include(rel)


def test_start_script_installs_only_what_is_missing():
    ps1 = (ROOT / "scripts" / "start_hbu.ps1").read_text(encoding="utf-8")
    cmd = (ROOT / "START_HBU.cmd").read_text(encoding="utf-8")
    assert "start_hbu.ps1" in cmd and "-ExecutionPolicy Bypass" in cmd
    assert "--no-index" in ps1 and "requirements-lock.txt" in ps1  # offline from the bundled wheelhouse first
    assert "Python.Python.3.12" in ps1  # Python installed only if not found
    assert "Rename-Item $Venv" in ps1 and "Remove-Item $Venv" not in ps1  # a copied .venv is kept, not deleted
    assert "hbu.app.launcher" in ps1
