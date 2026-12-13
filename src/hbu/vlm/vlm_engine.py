"""VLM orchestration: trigger -> keyframes -> adaptive prompt -> backend -> parse -> fuse.

Calls run on a background thread so video processing never waits for the
model; the latest finished result is attached to every frame. Results agree-
or disagree-fuse with the recognised activity, can confirm proxy object names
(bottle -> kettle) and are logged to ``vlm_log.jsonl``.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter, OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from hbu.config import Config, load_yaml
from hbu.perception.vocabulary import ObjectVocabulary
from hbu.pipeline import DescriptionStage
from hbu.schemas import FrameContext, SemanticResult
from hbu.utils.device import resolve_device
from hbu.vlm.backends import FallbackChain, build_backends
from hbu.vlm.keyframes import KeyframeBuffer, TriggerPolicy
from hbu.vlm.prompt_builder import Prompt, PromptBuilder, TaskPromptContext

log = logging.getLogger(__name__)

TaskProvider = Callable[[], tuple[TaskPromptContext | None, set[str]]]


def parse_response(text: str) -> dict[str, Any]:
    """Extract the JSON object from a model answer; fall back to plain text."""
    text = (text or "").strip()
    candidates = [text]
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        candidates.insert(0, fenced.group(1))
    start = text.find("{")
    if start >= 0:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidates.insert(0, text[start : i + 1])
                    break
    for c in candidates:
        for attempt in (c, c.replace("'", '"')):
            try:
                data = json.loads(attempt)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(data, dict):
                return data
    return {"description": text[:300]}


def _as_float(v: Any, default: float = 0.5) -> float:
    try:
        return max(0.0, min(1.0, float(v)))
    except (TypeError, ValueError):
        return default


class VLMEngine(DescriptionStage):
    def __init__(
        self,
        cfg: Config,
        vocab: ObjectVocabulary,
        labels: list[str],
        task_provider: TaskProvider | None = None,
        chain: FallbackChain | None = None,
    ) -> None:
        self.cfg = cfg
        v = cfg.vlm
        self.vocab = vocab
        self.labels = labels
        self.task_provider = task_provider or (lambda: (None, set()))
        self.chain = chain or build_backends(
            v.backends, v.anthropic, v.local_hf, resolve_device(cfg.perception.device), str(cfg.path("models/hf"))
        )
        safety = load_yaml(cfg.path(cfg.assist.safety_rules_file)) or {}
        fps = cfg.video.fps_target or 15.0
        self.fps = fps
        self.builder = PromptBuilder(
            load_yaml(cfg.path(v.templates_file)),
            vocab,
            labels,
            v.token_budget,
            v.triggers.low_confidence,
            cfg.interaction.near_distance,
            cfg.motion.still_speed,
            safety.get("fast_speed_per_s", 0.6),
            fps,
            v.recent_s,
        )
        self.trigger = TriggerPolicy(v.triggers, v.triggers.every_n_frames)
        self.keyframes = KeyframeBuffer(maxlen=max(4, int(fps * 2)))
        self._executor: ThreadPoolExecutor | None = None
        self._pending: tuple[Future, dict[str, Any], tuple] | None = None
        self._cache: OrderedDict[tuple, SemanticResult] = OrderedDict()
        self.reset_run(None)

    # ------------------------------------------------------------------ lifecycle
    def reset_run(self, run_dir: Path | None) -> None:
        self.latest: SemanticResult | None = None
        self.results: list[SemanticResult] = []
        self.history: list[dict[str, Any]] = []
        self.recent_ids: dict[int, float] = {}
        self.calls = 0
        self.cache_hits = 0
        self.backend_usage: Counter = Counter()
        self.trigger.reset()
        self.keyframes.clear()
        self.log_path = (run_dir / self.cfg.vlm.log_file) if run_dir else None
        if self.log_path and self.log_path.exists():
            self.log_path.unlink()

    def start(self, source: str | int | None, run_dir: Path | None) -> None:
        self.reset_run(run_dir)

    # ------------------------------------------------------------------ helpers
    def _record_history(self, ctx: FrameContext) -> None:
        for e in ctx.interaction_events:
            it = e.interaction
            verb = {"started": "started", "ended": "stopped", "changed": "now"}[e.kind]
            self.history.append(
                {
                    "timestamp": ctx.timestamp,
                    "text": f"{it.hand_side or ''} hand {verb} {it.relation.replace('_', ' ')} "
                    f"{it.object_label}".strip(),
                }
            )
        for it in ctx.interactions:
            self.recent_ids[it.object_id] = ctx.timestamp
        horizon = ctx.timestamp - self.cfg.vlm.recent_s
        self.recent_ids = {k: t for k, t in self.recent_ids.items() if t >= horizon}
        self.history = self.history[-20:]

    def _cache_key(self, ctx: FrameContext, prompt: Prompt) -> tuple:
        rels = tuple(sorted((i.relation, i.object_label) for i in ctx.interactions))
        act = ctx.activity.activity_label if ctx.activity else None
        return (prompt.template, act, rels, prompt.question)

    def _call(self, images: list[np.ndarray], prompt: Prompt, meta: dict[str, Any]) -> SemanticResult:
        t0 = time.perf_counter()
        try:
            raw, backend = self.chain.describe(images, prompt.text, self.cfg.vlm.max_tokens, prompt.system)
        except Exception as exc:
            raw, backend = json.dumps({"description": "", "error": str(exc)}), "none"
        latency = (time.perf_counter() - t0) * 1000.0
        data = parse_response(raw)
        act = data.get("activity")
        act = act if isinstance(act, str) and act in self.labels else None
        objects = (
            [str(o) for o in data.get("objects", []) if isinstance(o, (str, int, float))]
            if isinstance(data.get("objects"), list)
            else []
        )
        hyp = meta.get("hypothesis")
        return SemanticResult(
            text=str(data.get("description", ""))[:300],
            activity=act,
            objects=objects,
            confidence=_as_float(data.get("confidence")),
            assistance_suggestion=(str(data.get("assistance_suggestion") or "") or None),
            prompt=prompt.text,
            template=prompt.template,
            backend=backend,
            latency_ms=latency,
            frame_idx=meta["frame_idx"],
            agreement=(act == hyp) if act and hyp else None,
            raw_response=raw[:2000],
            step_answer=(str(data.get("step_answer") or "") or None),
        )

    def _write_log(self, result: SemanticResult, meta: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        row = {**meta, **result.to_dict()}
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def _accept(self, result: SemanticResult, meta: dict[str, Any]) -> None:
        self.latest = result
        self.results.append(result)
        self.backend_usage[result.backend] += 1
        self._write_log(result, meta)

    def _collect(self, wait: bool = False) -> None:
        if self._pending is None:
            return
        fut, meta, key = self._pending
        if wait or fut.done():
            self._accept(fut.result(), meta)
            self._store_cache(key)
            self._pending = None

    def _fuse(self, ctx: FrameContext) -> None:
        r = self.latest
        if r is None or ctx.activity is None or r.activity is None or r.backend in ("mock", "none"):
            return
        if ctx.frame_idx - r.frame_idx > self.fps * self.cfg.vlm.triggers.refresh_interval_s:
            return
        fcfg = self.cfg.vlm.fusion
        if r.confidence < fcfg.min_vlm_confidence:
            return
        if r.activity == ctx.activity.activity_label:
            ctx.activity.confidence = min(1.0, ctx.activity.confidence + fcfg.agree_boost)
            ctx.activity.source = f"{ctx.activity.source}+vlm"
        else:
            ctx.activity.source = "hybrid"
            ctx.activity.evidence = [*ctx.activity.evidence, f"VLM suggests {r.activity.replace('_', ' ')}"]

    def _confirm_objects(self, ctx: FrameContext) -> None:
        r = self.latest
        if r is None or r.backend in ("mock", "none") or not r.objects:
            return
        pending: dict[str, list] = {}
        for o in ctx.objects:
            if o.confirmed_label is None and self.vocab.needs_confirmation(o.label, o.raw_label):
                pending.setdefault(o.label, []).append(o)
        for label, tracks in pending.items():
            name = self.vocab.confirm_name(label, r.objects)
            if name and len(tracks) == 1:
                tracks[0].confirmed_label = name

    # ------------------------------------------------------------------ stage API
    def process(self, ctx: FrameContext, frame: np.ndarray | None) -> None:
        if frame is not None:
            self.keyframes.add(ctx.frame_idx, frame)
        self._collect(wait=not self.cfg.vlm.async_mode)
        self._record_history(ctx)
        reason = self.trigger.check(ctx)
        if reason and self._pending is None:
            task, completed = self.task_provider()
            if self.cfg.vlm.prompt_mode == "static":
                prompt = self.builder.build_static()
            else:
                prompt = self.builder.build(ctx, self.history, task, set(self.recent_ids), completed)
            meta = {
                "frame_idx": ctx.frame_idx,
                "timestamp": round(ctx.timestamp, 3),
                "trigger": reason,
                "hypothesis": ctx.activity.activity_label if ctx.activity else None,
                "gt_activity": (ctx.ground_truth or {}).get("activity"),
                "approx_prompt_tokens": prompt.approx_tokens,
                "entities": prompt.entities,
            }
            key = self._cache_key(ctx, prompt)
            if key in self._cache:
                cached = self._cache[key]
                self.cache_hits += 1
                result = SemanticResult(**{**cached.__dict__, "frame_idx": ctx.frame_idx, "latency_ms": 0.0})
                self._accept(result, {**meta, "cached": True})
            else:
                images = [img for _, img in self.keyframes.select(self.cfg.vlm.keyframe_count)]
                self.calls += 1
                if self.cfg.vlm.async_mode:
                    if self._executor is None:
                        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vlm")
                    self._pending = (self._executor.submit(self._call, images, prompt, meta), meta, key)
                else:
                    self._accept(self._call(images, prompt, meta), meta)
                    self._store_cache(key)
        ctx.semantic = self.latest
        self._fuse(ctx)
        self._confirm_objects(ctx)

    def _store_cache(self, key: tuple) -> None:
        if self.latest is None or self.latest.backend == "none":
            return
        self._cache[key] = self.latest
        while len(self._cache) > self.cfg.vlm.cache_size:
            self._cache.popitem(last=False)

    def finalize(self) -> dict[str, Any]:
        self._collect(wait=True)
        latencies = [r.latency_ms for r in self.results if r.latency_ms > 0]
        return {
            "vlm": {
                "calls": self.calls,
                "cache_hits": self.cache_hits,
                "triggers": self.trigger.count,
                "backend_usage": dict(self.backend_usage),
                "prompt_mode": self.cfg.vlm.prompt_mode,
                "mean_latency_ms": round(float(np.mean(latencies)), 1) if latencies else 0.0,
                "results": [
                    {k: v for k, v in r.to_dict().items() if k not in ("prompt", "raw_response")} for r in self.results
                ],
            }
        }

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
