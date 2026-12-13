"""Sounds made in code (no downloads): a siren WAV and the players that sound it.

``siren_wav()`` builds a rising/falling two-tone sweep as 16-bit mono WAV bytes. The
server plays it with ``winsound`` (Windows); the browser page plays the same bytes from
``/live/siren.wav``. :class:`MockPlayer` records calls for tests.
"""

from __future__ import annotations

import io
import logging
import sys
import wave
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def siren_wav(
    seconds: float = 2.0, rate: int = 22050, low: float = 650.0, high: float = 1300.0, volume: float = 0.6
) -> bytes:
    """One siren cycle (sweep up, then down); loops seamlessly."""
    n = int(seconds * rate)
    t = np.arange(n) / rate
    sweep = 0.5 - 0.5 * np.cos(2 * np.pi * t / seconds)  # 0 -> 1 -> 0
    freq = low + (high - low) * sweep
    phase = 2 * np.pi * np.cumsum(freq) / rate
    wave_ = np.sin(phase) + 0.25 * np.sign(np.sin(phase))  # a little square: carries further
    samples = (volume / 1.25 * wave_ * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def write_siren(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(siren_wav())
    return p


class SoundPlayer(ABC):
    @abstractmethod
    def play(self, wav: str | Path, loop: bool = False) -> None:
        """Start playing (returns at once); replaces whatever is playing."""

    @abstractmethod
    def stop(self) -> None:
        """Silence."""


class NullPlayer(SoundPlayer):
    def play(self, wav: str | Path, loop: bool = False) -> None:
        return None

    def stop(self) -> None:
        return None


class MockPlayer(SoundPlayer):
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, bool]] = []
        self.playing: str | None = None

    def play(self, wav: str | Path, loop: bool = False) -> None:
        self.calls.append(("play", Path(wav).name, loop))
        self.playing = Path(wav).name

    def stop(self) -> None:
        self.calls.append(("stop", "", False))
        self.playing = None


class WinsoundPlayer(SoundPlayer):
    """Windows only; asynchronous, so the caller never waits for the sound."""

    def play(self, wav: str | Path, loop: bool = False) -> None:
        import winsound

        flags = winsound.SND_FILENAME | winsound.SND_ASYNC | (winsound.SND_LOOP if loop else 0)
        try:
            winsound.PlaySound(str(wav), flags)
        except RuntimeError as exc:  # no audio device
            log.warning("Cannot play sound: %s", exc)

    def stop(self) -> None:
        import winsound

        winsound.PlaySound(None, 0)


def default_player(enabled: bool = True) -> SoundPlayer:
    return WinsoundPlayer() if enabled and sys.platform == "win32" else NullPlayer()
