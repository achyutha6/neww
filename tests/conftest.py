from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hbu.config import Config, load_config  # noqa: E402

OFFLINE_OVERRIDES = {
    "vlm": {"backends": ["mock"], "async_mode": False},
    "assist": {"tts_engines": ["silent"]},
    "hands": {"backend": "mock"},
}


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    """Offline configuration: mock VLM, silent TTS, outputs in a temp dir."""
    c = load_config(overrides=OFFLINE_OVERRIDES, use_env=False)
    return c.updated({"output": {"dir": str(tmp_path / "outputs")}})


@pytest.fixture(scope="session")
def tea_sample(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A short rendered synthetic tea video with its ground-truth sidecar."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_synthetic_video import make_video

    out = tmp_path_factory.mktemp("samples")
    video, _ = make_video("normal", out, fps=15.0)
    return video


@pytest.fixture(autouse=True)
def _records_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the live records folder (a path relative to the project) inside the test's temp dir,
    so no test reads, writes or cleans up the real outputs/records."""
    import hbu.safety.config as sc

    original = sc.load_safety_config

    def load(path):  # type: ignore[no-untyped-def]
        s = original(path)
        if not Path(s.behaviour.records_dir).is_absolute():
            s = s.updated({"behaviour": {"records_dir": str(tmp_path / "live_records")}})
        return s

    monkeypatch.setattr(sc, "load_safety_config", load)
