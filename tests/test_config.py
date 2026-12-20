from hbu.config import env_overrides, load_config


def test_default_config_loads_and_resolves_paths():
    cfg = load_config(use_env=False)
    assert cfg.detector.model == "yolov8n.pt"
    assert cfg.assist.active_task == ""  # C1: no routine by default
    assert cfg.path(cfg.vocabulary_file).exists()


def test_overrides_and_env(monkeypatch):
    env = {
        "HBU_VLM__BACKENDS": "[mock]",
        "HBU_PERCEPTION__DEVICE": "cpu",
        "OTHER": "x",
        "HBU_ASSIST__MODALITIES__AUDIO": "false",
    }
    ov = env_overrides(env)
    assert ov == {
        "vlm": {"backends": ["mock"]},
        "perception": {"device": "cpu"},
        "assist": {"modalities": {"audio": False}},
    }
    monkeypatch.setenv("HBU_VIDEO__FPS_TARGET", "10")
    cfg = load_config(overrides={"activity": {"window_size": 12}})
    assert cfg.video.fps_target == 10
    assert cfg.activity.window_size == 12
    updated = cfg.updated({"vlm": {"prompt_mode": "static"}})
    assert updated.vlm.prompt_mode == "static" and cfg.vlm.prompt_mode == "adaptive"
