"""Step 17 (requirement 1, Q11): single photo analysis: people with IDs, skeleton, posture, objects,
relations, a short description and the annotated image; never saved."""

from __future__ import annotations

import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from hbu.app.api import create_app
from hbu.live.behaviour import SeenObject
from hbu.photo import analyze_photo, describe, posture
from hbu.schemas import BBox, PersonState
from hbu.synthetic.skeleton import POSES, keypoints


def person(pose_name: str, pid: int = 1, legs: bool = True) -> PersonState:
    k = keypoints(POSES[pose_name])
    if not legs:
        k[11:, 2] = 0.0
    vis = k[k[:, 2] > 0]
    return PersonState(pid, BBox(vis[:, 0].min(), vis[:, 1].min(), vis[:, 0].max(), vis[:, 1].max()), pose=k)


def fakes():
    people = [person("stand"), person("sit_chair", 2)]
    objs = [SeenObject("dining table", 0.8, BBox(100, 300, 540, 470), 0.0),
            SeenObject("cup", 0.9, BBox(200, 270, 240, 310), 0.0),
            SeenObject("person", 0.9, BBox(0, 0, 10, 10), 0.0)]  # fmt: skip
    return (lambda img: people), (lambda img: objs)


def test_posture_of_a_still_photo():
    assert posture(person("stand")) == "standing"
    assert posture(person("sit_chair")) == "sitting"
    assert posture(person("lie")) == "lying_down"
    assert posture(person("stand", legs=False)) == "unclear"  # stated, not guessed


def test_analysis_lists_people_objects_relations_and_draws(cfg):
    est, det = fakes()
    img = np.full((480, 640, 3), 40, np.uint8)
    out = analyze_photo(img, cfg, est, det)
    assert [p["id"] for p in out["people"]] == [1, 2]
    assert {p["posture"] for p in out["people"]} == {"standing", "sitting"}
    assert [o["label"] for o in out["objects"]] == ["cup", "dining table"]  # person boxes come from the pose model
    assert "cup on dining table" in out["relations"]
    assert out["description"].startswith("2 people: person #1")
    assert "Objects: a cup and a dining table." in out["description"]
    drawn = cv2.imdecode(np.frombuffer(base64.b64decode(out["image"]), np.uint8), cv2.IMREAD_COLOR)
    assert drawn.shape == img.shape and np.abs(drawn.astype(int) - img).sum() > 0


def test_description_when_nothing_is_seen():
    assert describe([], [], []) == "No person is visible. No object was recognised."


def test_photo_route(cfg, tmp_path):
    app = create_app(cfg)
    app.state.photo_models = fakes()
    client = TestClient(app)
    ok, buf = cv2.imencode(".png", np.full((480, 640, 3), 40, np.uint8))
    r = client.post("/analyze/photo", files={"file": ("room.png", buf.tobytes(), "image/png")})
    assert r.status_code == 200 and r.json()["people"][0]["id"] == 1
    assert client.post("/analyze/photo", files={"file": ("a.gif", b"GIF89a", "image/gif")}).status_code == 415
    assert client.post("/analyze/photo", files={"file": ("a.jpg", b"not an image", "image/jpeg")}).status_code == 400
    assert not any(tmp_path.iterdir())  # nothing written


@pytest.mark.slow
def test_real_models_on_a_synthetic_frame(cfg):
    from hbu.photo import load_models
    from hbu.synthetic import generate_scenario
    from hbu.synthetic.renderer import render_frame

    sc = generate_scenario("tea", "normal")
    img = render_frame(sc.frames[len(sc.frames) // 2], sc.width, sc.height)
    est, det = load_models(cfg, "yolov8n-pose.pt", "yolov8n.pt")
    out = analyze_photo(img, cfg, est, det)
    assert out["image"] and isinstance(out["description"], str) and out["width"] == img.shape[1]
