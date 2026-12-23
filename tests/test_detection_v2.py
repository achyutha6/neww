"""Everyday-object detection after the 2026-12-23 validations: the larger detector for photo and video
analysis only (the live lanes keep the small one), stricter thresholds for often-confused labels, YOLOE's
everyday names mapped (office desk -> table, lamp shade -> lamp...), "crayon" no longer shown, the table drawn,
and a photo with only the upper body never called "lying down"."""

from __future__ import annotations

import numpy as np

from hbu.assist.overlay import Overlay
from hbu.live.task_lane import lane_config
from hbu.perception.detector_tracker import offline_or_live
from hbu.perception.open_vocab import OpenVocabDetector
from hbu.photo import posture
from hbu.schemas import BBox, FrameContext, PersonState, Track
from hbu.synthetic.skeleton import POSES, keypoints


def test_photo_and_video_use_the_larger_detector_live_lanes_do_not(cfg, tmp_path):
    d = cfg.detector
    assert d.offline_model == "yolov8m.pt" and d.model == "yolov8n.pt"
    assert offline_or_live(d, cfg.path(d.weights_dir)) == "yolov8m.pt"  # bundled in models/
    assert offline_or_live(d, tmp_path) == "yolov8n.pt"  # weights missing: the small one, nothing downloaded
    lane = lane_config(cfg, "", 3.0)
    assert offline_or_live(lane.detector, cfg.path(d.weights_dir)) == "yolov8n.pt"  # live analysis stays light


def test_often_confused_labels_need_more_confidence(cfg):
    assert cfg.detector.class_min_conf["scissors"] >= 0.5 and cfg.detector.class_min_conf["remote"] >= 0.4


def test_yoloe_everyday_names_are_mapped_and_crayon_is_not_shown(cfg):
    det = OpenVocabDetector(cfg)
    for name in ("office desk", "lamp shade", "converter", "wall clock", "eraser", "ruler", "vegetable"):
        assert name in det.allow
    assert det.synonyms["office desk"] == "table" and det.synonyms["converter"] == "charger"
    assert "crayon" not in det.allow  # it was a false label for a knife in 3 real tests


def test_the_table_is_drawn_with_up_to_20_boxes(cfg):
    ov = Overlay(cfg.overlay.model_copy(update={"side_panel": False}))
    assert cfg.overlay.max_object_labels == 20
    ctx = FrameContext(0, 0.0, (320, 240), objects=[Track(1, "table", BBox(10, 150, 300, 230), conf=0.8)])
    out = ov.draw(np.zeros((240, 320, 3), np.uint8), ctx)
    assert out[150:231, 10:301].any()


def test_photo_with_only_the_upper_body_is_not_lying_down():
    k = keypoints(POSES["lie"])
    k[11:, 2] = 0.0  # hips and legs out of view (a person behind a table)
    vis = k[k[:, 2] > 0]
    p = PersonState(1, BBox(vis[:, 0].min(), vis[:, 1].min(), vis[:, 0].max(), vis[:, 1].max()), pose=k)
    assert posture(p) not in ("lying_down", "bending", "sitting", "standing")  # needs the hips and legs
