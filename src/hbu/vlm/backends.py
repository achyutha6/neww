"""Vision-language model backends behind one interface.

* :class:`MockBackend`: deterministic, offline; echoes the structured facts in the prompt.
  It cannot see the image, so its answers are never used to raise confidence.
* :class:`AnthropicBackend`: Claude via the Anthropic SDK (images sent as base64 JPEG).
* :class:`LocalHFBackend`: a small open VLM (SmolVLM) through Hugging Face transformers.
* :class:`FallbackChain`: tries the configured backends in order.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
from abc import ABC, abstractmethod

import cv2
import numpy as np

from hbu.config import AnthropicCfg, LocalHFCfg

log = logging.getLogger(__name__)


class BackendUnavailable(RuntimeError):
    """The backend cannot be used (missing package, key or weights)."""


class BackendError(RuntimeError):
    """A call failed (network, refusal, timeout)."""


class VLMBackend(ABC):
    name: str = "base"

    def available(self) -> bool:
        return True

    @abstractmethod
    def describe(self, images: list[np.ndarray], prompt: str, max_tokens: int, system: str = "") -> str:
        """Return the model's text answer for BGR ``images`` and ``prompt``."""


def encode_jpeg(image: np.ndarray, max_side: int = 768, quality: int = 85) -> bytes:
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise BackendError("JPEG encoding failed")
    return buf.tobytes()


class MockBackend(VLMBackend):
    name = "mock"

    _HYP = re.compile(r"Hypothesis:\s*([a-z_]+)\s*\(([\d.]+)\)")
    _OBJ = re.compile(r"Objects:\s*(.+)")

    def describe(self, images: list[np.ndarray], prompt: str, max_tokens: int, system: str = "") -> str:
        hyp = self._HYP.search(prompt)
        objs = self._OBJ.search(prompt)
        objects: list[str] = []
        if objs:
            for part in objs.group(1).split(";"):
                name = part.strip().split("#")[0].split("(")[0].strip()
                if name and name not in objects:
                    objects.append(name)
        if hyp:
            activity = hyp.group(1)
            desc = f"The person appears to be {activity.replace('_', ' ')}."
        else:
            activity = None
            desc = "A person at a table with some objects."
        return json.dumps(
            {
                "activity": activity,
                "objects": objects,
                "confidence": 0.5,
                "description": desc,
                "assistance_suggestion": "",
                "step_answer": activity.replace("_", " ") if activity else "",
            }
        )


class AnthropicBackend(VLMBackend):
    """Claude through the official Anthropic SDK.

    Considered available when the SDK is installed and credentials are configured
    (``ANTHROPIC_API_KEY``, ``ANTHROPIC_AUTH_TOKEN`` or an ``ANTHROPIC_PROFILE`` from
    ``ant auth login``).
    """

    name = "anthropic"
    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(self, cfg: AnthropicCfg) -> None:
        self.cfg = cfg
        self._client = None

    def available(self) -> bool:
        # Check credentials first: importing the SDK takes seconds and is pointless without them.
        if not any(os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE")):
            return False
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False
        return True

    def _get_client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(timeout=self.cfg.timeout_s, max_retries=self.cfg.max_retries)
        return self._client

    def describe(self, images: list[np.ndarray], prompt: str, max_tokens: int, system: str = "") -> str:
        import anthropic

        content: list[dict] = []
        for img in images:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64.standard_b64encode(encode_jpeg(img)).decode("ascii"),
                    },
                }
            )
        content.append({"type": "text", "text": prompt})
        kwargs: dict = {
            "model": self.cfg.model,
            "max_tokens": max(max_tokens, 1024),
            "messages": [{"role": "user", "content": content}],
            "output_config": {"effort": self.cfg.effort},
        }
        if system:
            kwargs["system"] = system
        client = self._get_client()
        try:
            if self.cfg.server_fallbacks:
                response = client.beta.messages.create(betas=[self.FALLBACK_BETA], fallbacks="default", **kwargs)
            else:
                response = client.messages.create(**kwargs)
        except anthropic.AuthenticationError as exc:
            raise BackendUnavailable(f"Anthropic authentication failed: {exc}") from exc
        except anthropic.RateLimitError as exc:
            raise BackendError(f"Anthropic rate limit: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise BackendError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise BackendError(f"Anthropic connection error: {exc}") from exc
        if response.stop_reason == "refusal":
            raise BackendError("Anthropic model declined the request")
        text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
        if not text:
            raise BackendError("Empty response from Anthropic")
        return text


class LocalHFBackend(VLMBackend):
    """Small local VLM (default SmolVLM-256M-Instruct), loaded lazily on first use."""

    name = "local_hf"

    def __init__(self, cfg: LocalHFCfg, device: str = "cpu", cache_dir: str | None = None) -> None:
        self.cfg = cfg
        self.device = device
        self.cache_dir = cache_dir
        self._model = None
        self._processor = None

    def available(self) -> bool:
        try:
            import transformers  # noqa: F401
        except ImportError:
            return False
        return True

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForVision2Seq, AutoProcessor

            self._processor = AutoProcessor.from_pretrained(self.cfg.model, cache_dir=self.cache_dir)
            dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
            self._model = AutoModelForVision2Seq.from_pretrained(
                self.cfg.model, torch_dtype=dtype, cache_dir=self.cache_dir
            ).to(self.device)
            self._model.eval()
        except Exception as exc:  # download blocked, incompatible versions
            raise BackendUnavailable(f"Cannot load local VLM {self.cfg.model}: {exc}") from exc

    def describe(self, images: list[np.ndarray], prompt: str, max_tokens: int, system: str = "") -> str:
        self._load()
        import torch
        from PIL import Image

        pil = []
        for img in images:
            h, w = img.shape[:2]
            s = min(1.0, self.cfg.max_image_side / max(h, w))
            small = cv2.resize(img, (int(w * s), int(h * s))) if s < 1 else img
            pil.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        text = (system + "\n\n" + prompt) if system else prompt
        messages = [{"role": "user", "content": [*({"type": "image"} for _ in pil), {"type": "text", "text": text}]}]
        chat = self._processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self._processor(text=chat, images=pil, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        new_tokens = out[:, inputs["input_ids"].shape[1] :]
        return self._processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


class FallbackChain:
    """Try backends in order; skip unavailable ones and fall through on errors."""

    def __init__(self, backends: list[VLMBackend]) -> None:
        self.backends = backends
        self.failures: dict[str, int] = {}
        self._disabled: set[str] = set()

    @property
    def names(self) -> list[str]:
        return [b.name for b in self.backends]

    def active_names(self) -> list[str]:
        return [b.name for b in self.backends if b.name not in self._disabled and b.available()]

    def describe(self, images: list[np.ndarray], prompt: str, max_tokens: int, system: str = "") -> tuple[str, str]:
        errors = []
        for b in self.backends:
            if b.name in self._disabled or not b.available():
                continue
            try:
                return b.describe(images, prompt, max_tokens, system), b.name
            except BackendUnavailable as exc:
                log.warning("VLM backend %s unavailable, disabling: %s", b.name, exc)
                self._disabled.add(b.name)
                errors.append(f"{b.name}: {exc}")
            except Exception as exc:
                self.failures[b.name] = self.failures.get(b.name, 0) + 1
                log.warning("VLM backend %s failed: %s", b.name, exc)
                errors.append(f"{b.name}: {exc}")
        raise BackendError("All VLM backends failed: " + "; ".join(errors) if errors else "No VLM backend available")


def build_backends(
    names: list[str], anthropic_cfg: AnthropicCfg, hf_cfg: LocalHFCfg, device: str = "cpu", hf_cache: str | None = None
) -> FallbackChain:
    out: list[VLMBackend] = []
    for n in names:
        if n == "mock":
            out.append(MockBackend())
        elif n == "anthropic":
            out.append(AnthropicBackend(anthropic_cfg))
        elif n == "local_hf":
            out.append(LocalHFBackend(hf_cfg, device, hf_cache))
        else:
            raise ValueError(f"Unknown VLM backend {n!r} (choose mock, anthropic, local_hf)")
    return FallbackChain(out)
