"""Text-to-speech with an engine chain: pyttsx3 (offline) -> gTTS (online) -> silent.

Speech is synthesised to audio files (so the web app can play them) on a
background thread; :meth:`TTSService.speak` returns immediately.
"""

from __future__ import annotations

import logging
import queue
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger(__name__)


class TTSEngine(ABC):
    name = "base"
    extension = ".wav"

    def available(self) -> bool:
        return True

    @abstractmethod
    def synthesize(self, text: str, path: Path) -> bool:
        """Write speech for ``text`` to ``path``; return False on failure."""


class Pyttsx3Engine(TTSEngine):
    name = "pyttsx3"
    extension = ".wav"

    def available(self) -> bool:
        try:
            import pyttsx3  # noqa: F401
        except ImportError:
            return False
        return True

    def synthesize(self, text: str, path: Path) -> bool:
        import pyttsx3

        engine = pyttsx3.init()
        try:
            engine.save_to_file(text, str(path))
            engine.runAndWait()
        finally:
            engine.stop()
        return path.is_file() and path.stat().st_size > 0


class GTTSEngine(TTSEngine):
    name = "gtts"
    extension = ".mp3"

    def __init__(self, language: str = "en") -> None:
        self.language = language

    def available(self) -> bool:
        try:
            import gtts  # noqa: F401
        except ImportError:
            return False
        return True

    def synthesize(self, text: str, path: Path) -> bool:
        from gtts import gTTS

        gTTS(text=text, lang=self.language).save(str(path))
        return path.is_file() and path.stat().st_size > 0


class SilentEngine(TTSEngine):
    """Last resort: no audio, the message stays text-only."""

    name = "silent"

    def synthesize(self, text: str, path: Path) -> bool:
        return False


def build_engines(names: list[str], language: str = "en") -> list[TTSEngine]:
    table: dict[str, Callable[[], TTSEngine]] = {
        "pyttsx3": Pyttsx3Engine,
        "gtts": lambda: GTTSEngine(language),
        "silent": SilentEngine,
    }
    return [table[n]() for n in names if n in table]


class TTSChain:
    def __init__(self, engines: list[TTSEngine]) -> None:
        self.engines = engines
        self._broken: set[str] = set()

    def synthesize(self, text: str, stem: Path) -> str | None:
        """Try each engine; return the audio path or None (silent)."""
        for e in self.engines:
            if e.name in self._broken or not e.available():
                continue
            path = stem.with_suffix(e.extension)
            try:
                if e.synthesize(text, path):
                    return str(path)
            except Exception as exc:  # engine/driver failure, no network for gTTS
                log.warning("TTS engine %s failed (%s); trying the next one", e.name, exc)
                self._broken.add(e.name)
        return None


class TTSService:
    """Non-blocking wrapper: a worker thread synthesises queued messages in order."""

    def __init__(self, chain: TTSChain, asynchronous: bool = True) -> None:
        self.chain = chain
        self.asynchronous = asynchronous
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            text, stem, callback = item
            try:
                callback(self.chain.synthesize(text, stem))
            finally:
                self._q.task_done()

    def speak(self, text: str, stem: Path, callback: Callable[[str | None], None]) -> None:
        stem.parent.mkdir(parents=True, exist_ok=True)
        if not self.asynchronous:
            callback(self.chain.synthesize(text, stem))
            return
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._worker, name="tts", daemon=True)
            self._thread.start()
        self._q.put((text, stem, callback))

    def flush(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._q.join()

    def close(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._q.put(None)
            self._thread.join(timeout=30)
        self._thread = None
