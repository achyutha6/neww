import json

from hbu.factory import build_pipeline


def test_pipeline_end_to_end_on_synthetic_video(cfg, tea_sample, tmp_path):
    cfg = cfg.updated({"video": {"max_frames": 120}})
    pipe = build_pipeline(cfg)
    try:
        result = pipe.run(tea_sample, tmp_path / "run")
    finally:
        pipe.close()
    assert result.frames == 120
    assert result.video_path is not None and result.video_path.stat().st_size > 1000
    data = json.loads(result.log_path.read_text())
    assert data["meta"]["frames"] == 120
    assert len(data["frames"]) == 120
    assert "perception" in data["timing"]["stages"]
    # requirement 10: a plain-text summary is stored with every analysis
    summary = data["video_summary"]
    assert summary["text"].startswith("The video lasts 8 s.") and "SYNTHETIC" in summary["text"]
    assert result.summary["video_summary"]["text"] == summary["text"]
