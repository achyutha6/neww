"""Per-stage latency recording used for FPS reports and the efficiency evaluation."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager


class StageTimer:
    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = defaultdict(list)
        self._frames = 0
        self._start: float | None = None
        self._elapsed = 0.0

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.samples[name].append((time.perf_counter() - t0) * 1000.0)

    def record(self, name: str, ms: float) -> None:
        self.samples[name].append(ms)

    def start(self) -> None:
        self._start = time.perf_counter()

    def frame_done(self) -> None:
        self._frames += 1
        if self._start is not None:
            self._elapsed = time.perf_counter() - self._start

    @property
    def fps(self) -> float:
        return self._frames / self._elapsed if self._elapsed > 0 else 0.0

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for name, vals in self.samples.items():
            if not vals:
                continue
            s = sorted(vals)
            out[name] = {
                "mean_ms": round(sum(vals) / len(vals), 3),
                "p95_ms": round(s[min(len(s) - 1, int(0.95 * len(s)))], 3),
                "count": len(vals),
            }
        return out

    def report(self) -> dict[str, object]:
        return {
            "frames": self._frames,
            "wall_s": round(self._elapsed, 3),
            "fps": round(self.fps, 2),
            "stages": self.summary(),
        }
