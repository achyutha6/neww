"""Typed configuration loaded from ``configs/default.yaml``.

Every tunable number in the project lives in the YAML files under ``configs/``.
This module validates them with pydantic, resolves relative paths against the
project root and applies ``HBU_SECTION__KEY=value`` environment overrides.
"""

from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"
ENV_PREFIX = "HBU_"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoggingCfg(_Section):
    level: str = "INFO"


class OutputCfg(_Section):
    dir: str = "outputs"
    save_video: bool = True
    save_audio: bool = True


class VideoCfg(_Section):
    fps_target: float = 15.0
    resize_width: int = 640
    max_frames: int = 0


class SyntheticNoiseCfg(_Section):
    bbox_jitter_px: float = 1.5
    landmark_jitter_px: float = 1.0
    drop_prob: float = 0.02
    conf_range: list[float] = Field(default_factory=lambda: [0.55, 0.95])
    seed: int = 0


class PerceptionCfg(_Section):
    mode: str = "auto"
    device: str = "auto"
    imgsz: int = 640
    detect_stride: int = 1
    detect_interval_s: float = 0.0  # > 0: detect objects at most this often in real time (replaces the stride)
    face_region_ratio: float = 0.28
    synthetic_noise: SyntheticNoiseCfg = Field(default_factory=SyntheticNoiseCfg)


class OpenVocabCfg(_Section):
    enabled: bool = False
    model: str = "yolov8s-worldv2.pt"
    classes: list[str] = Field(default_factory=list)  # offline videos, when enabled (replaces the COCO detector)
    live_classes: list[str] = Field(default_factory=list)  # a YOLO-World live model's class list
    live_model: str = "yoloe-11s-seg-pf.pt"  # live and photo extra objects (YOLOE prompt-free: 4,585 names)
    live_ignore: list[str] = Field(default_factory=list)  # body, clothing and room tags left out
    live_allow: list[str] = Field(default_factory=list)  # only these extra-object names are shown (empty = all)
    live_allow_more: list[str] = Field(default_factory=list)  # added to live_allow (names found in validation)
    live_synonyms: dict[str, str] = Field(default_factory=dict)  # e.g. iphone -> phone
    video_extra: bool = True  # analysed videos: also the extra objects (cutting board, vegetables, pan...)
    video_extra_interval_s: float = 1.0  # at most once per second of video, reused on the frames between
    video_extra_imgsz: int = 640


class DetectorCfg(_Section):
    model: str = "yolov8n.pt"
    weights_dir: str = "models"
    conf: float = 0.3
    iou: float = 0.5
    classes_of_interest: list[str] = Field(default_factory=list)
    offline_model: str = "yolov8m.pt"  # photo and video analysis: larger, more objects (speed is not critical)
    offline_conf: float = 0.25  # threshold of the offline model
    class_min_conf: dict[str, float] = Field(default_factory=dict)  # stricter thresholds for often-confused labels
    sure_conf: float = 0.4  # photos: below this an object is reported as "possibly" (not clearly visible)
    use_offline_model: bool = True  # False in the live lanes (they keep `model`, the fall monitor's 4 fps rule)
    all_classes: bool = False  # addition A: every class of the model (80 COCO) instead of classes_of_interest
    exclude: list[str] = Field(default_factory=list)  # classes never reported, with all_classes (live and offline)
    open_vocab: OpenVocabCfg = Field(default_factory=OpenVocabCfg)


class TrackerCfg(_Section):
    type: str = "bytetrack"
    history_len: int = 60
    ghost_frames: int = 10
    velocity_frames: int = 5
    match_iou: float = 0.3


class HandsCfg(_Section):
    backend: str = "mediapipe"
    max_hands: int = 2
    detection_confidence: float = 0.5
    tracking_confidence: float = 0.5
    model_path: str = "models/hand_landmarker.task"
    model_url: str = ""
    finger_extension_ratio: float = 1.15
    pinch_ratio: float = 0.35
    mirrored_input: bool = False
    every_n_frames: int = 1
    interval_s: float = 0.0  # > 0: run the hand landmarker at most this often in real time (replaces every_n)


class PoseCfg(_Section):
    enabled: bool = False
    model: str = "yolov8n-pose.pt"


class InteractionCfg(_Section):
    rules_file: str = "configs/interaction_rules.yaml"
    near_distance: float = 0.12
    touch_distance: float = 0.025
    hold_overlap: float = 0.15
    motion_coupling_min: float = 0.6
    min_start_frames: int = 3
    min_end_frames: int = 4
    ema_alpha: float = 0.4
    object_near_distance: float = 0.18


class MotionCfg(_Section):
    window: int = 30
    still_speed: float = 0.002
    periodicity_min_lag: int = 3
    periodicity_max_lag: int = 20
    periodicity_threshold: float = 0.45


class ClassifierCfg(_Section):
    n_estimators: int = 150
    max_depth: int = 12
    random_state: int = 0


class ActivityCfg(_Section):
    activities_file: str = "configs/activities.yaml"
    window_size: int = 20
    stride: int = 5
    rule_weight: float = 0.5
    unknown_threshold: float = 0.35
    min_hand_visible: float = 0.5  # hands seen in less of a window than this = unclear
    min_segment_windows: int = 2
    center_align: bool = True
    classifier_path: str = "models/activity_clf.joblib"
    classifier: ClassifierCfg = Field(default_factory=ClassifierCfg)


class TriggerCfg(_Section):
    on_interaction_change: bool = True
    on_activity_change: bool = True
    low_confidence: float = 0.5
    refresh_interval_s: float = 8.0
    cooldown_s: float = 3.0
    every_n_frames: int = 0


class FusionCfg(_Section):
    agree_boost: float = 0.15
    min_vlm_confidence: float = 0.5


class AnthropicCfg(_Section):
    model: str = "claude-opus-5-5"
    effort: str = "low"
    timeout_s: float = 30.0
    max_retries: int = 1
    server_fallbacks: bool = True


class LocalHFCfg(_Section):
    model: str = "HuggingFaceTB/SmolVLM-256M-Instruct"
    max_image_side: int = 384


class VLMCfg(_Section):
    backends: list[str] = Field(default_factory=lambda: ["mock"])
    prompt_mode: str = "adaptive"
    templates_file: str = "configs/prompt_templates.yaml"
    max_tokens: int = 300
    token_budget: int = 450
    recent_s: float = 6.0
    keyframe_count: int = 2
    async_mode: bool = True
    cache_size: int = 64
    log_file: str = "vlm_log.jsonl"
    triggers: TriggerCfg = Field(default_factory=TriggerCfg)
    fusion: FusionCfg = Field(default_factory=FusionCfg)
    anthropic: AnthropicCfg = Field(default_factory=AnthropicCfg)
    local_hf: LocalHFCfg = Field(default_factory=LocalHFCfg)


class ModalitiesCfg(_Section):
    text: bool = True
    audio: bool = True
    visual: bool = True


class AssistCfg(_Section):
    modalities: ModalitiesCfg = Field(default_factory=ModalitiesCfg)
    language: str = "en"
    strings_dir: str = "configs/strings"
    verbosity: str = "normal"
    quiet_mode: bool = False
    cooldown_s: float = 4.0
    min_gap_s: float = 1.0
    viewpoint: str = "facing"
    dedup_window_s: float = 20.0
    safety_cooldown_s: float = 6.0
    descriptive_interval_s: float = 10.0
    summary_min_object_s: float = 1.0  # video summary lists objects seen at least this long
    safety_rules_file: str = "configs/safety_rules.yaml"
    tasks_dir: str = "configs/tasks"
    active_task: str = ""
    step_confirm_windows: int = 2
    tts_engines: list[str] = Field(default_factory=lambda: ["pyttsx3", "gtts", "silent"])
    tts_async: bool = True
    output: Literal["speech", "text", "both"] = "both"  # Q8: assistance spoken, shown as text, or both


class RelationsCfg(_Section):
    """Object-to-object relations (addition B): on, next to, near, from 2-D boxes."""

    enabled: bool = True
    surfaces: list[str] = Field(
        default_factory=lambda: ["table", "dining table", "desk", "shelf", "counter", "bench", "bed", "couch",
                                 "chair", "cutting board", "tray"]  # fmt: skip
    )
    ignore: list[str] = Field(default_factory=list)  # names never used in relations
    min_object_conf: float = 0.3  # boxes below this confidence are left out
    top_share: float = 0.35  # "on": the bottom edge lies in this top share of the surface box
    next_to_gap: float = 0.6  # "next to": gap at most this many mean object widths
    near_distance: float = 2.5  # "near": centres at most this many object sizes apart
    min_conf: float = 0.55  # relations below this (smoothed) confidence are not reported
    smoothing: float = 0.5  # weight of the newest frame in the smoothed confidence
    min_seen: int = 2  # updates a relation must hold before it is reported


class OverlayCfg(_Section):
    side_panel: bool = True
    side_panel_width: int = 270
    font_scale: float = 0.5
    draw_hands: bool = True
    draw_interactions: bool = True
    max_object_labels: int = 20  # at most this many object boxes per frame (highest confidence first)


class AppCfg(_Section):
    max_upload_mb: int = 200
    allowed_extensions: list[str] = Field(default_factory=lambda: [".mp4"])
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    job_ttl_s: int = 3600
    max_processing_s: int = 900


class Config(_Section):
    logging: LoggingCfg = Field(default_factory=LoggingCfg)
    output: OutputCfg = Field(default_factory=OutputCfg)
    video: VideoCfg = Field(default_factory=VideoCfg)
    perception: PerceptionCfg = Field(default_factory=PerceptionCfg)
    detector: DetectorCfg = Field(default_factory=DetectorCfg)
    vocabulary_file: str = "configs/object_vocabulary.yaml"
    safety_file: str = "configs/safety.yaml"
    tracker: TrackerCfg = Field(default_factory=TrackerCfg)
    hands: HandsCfg = Field(default_factory=HandsCfg)
    pose: PoseCfg = Field(default_factory=PoseCfg)
    interaction: InteractionCfg = Field(default_factory=InteractionCfg)
    motion: MotionCfg = Field(default_factory=MotionCfg)
    activity: ActivityCfg = Field(default_factory=ActivityCfg)
    vlm: VLMCfg = Field(default_factory=VLMCfg)
    assist: AssistCfg = Field(default_factory=AssistCfg)
    overlay: OverlayCfg = Field(default_factory=OverlayCfg)
    relations: RelationsCfg = Field(default_factory=RelationsCfg)
    app: AppCfg = Field(default_factory=AppCfg)

    root: Path = Field(default=PROJECT_ROOT, exclude=True)

    def path(self, value: str | Path) -> Path:
        """Resolve a config path relative to the project root."""
        p = Path(value)
        return p if p.is_absolute() else (self.root / p)

    def updated(self, overrides: dict[str, Any]) -> Config:
        """Return a copy with nested ``overrides`` merged in (validated)."""
        data = self.model_dump(exclude={"root"})
        _deep_merge(data, overrides)
        return Config(**data, root=self.root)


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def env_overrides(environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Collect ``HBU_A__B=value`` variables into a nested override dict.

    Values are parsed as YAML so ``true``, ``3``, ``[mock]`` keep their types.
    """
    environ = dict(os.environ if environ is None else environ)
    result: dict[str, Any] = {}
    for name, raw in environ.items():
        if not name.startswith(ENV_PREFIX) or "__" not in name:
            continue
        keys = [k.lower() for k in name[len(ENV_PREFIX) :].split("__") if k]
        node = result
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        try:
            node[keys[-1]] = yaml.safe_load(raw)
        except yaml.YAMLError:
            node[keys[-1]] = raw
    return result


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    use_env: bool = True,
) -> Config:
    """Load, merge and validate the configuration."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if use_env:
        _deep_merge(data, env_overrides())
    if overrides:
        _deep_merge(data, overrides)
    root = cfg_path.resolve().parent.parent
    return Config(**data, root=root)


@lru_cache(maxsize=32)
def _load_yaml_cached(path: str, mtime: float) -> Any:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_yaml(path: str | Path) -> Any:
    """Read a YAML side file (activities, prompt templates, ...); cached per mtime, returns a copy."""
    p = str(path)
    return copy.deepcopy(_load_yaml_cached(p, os.path.getmtime(p)))
