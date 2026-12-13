import cv2
import numpy as np

from hbu.utils.video_io import VideoWriter, _iter_live, _valid_fps, iter_frames, probe, resize_keep_aspect


def _write(path, n=30, fps=30.0, size=(64, 48)):
    with VideoWriter(path, fps) as w:
        for i in range(n):
            img = np.zeros((size[1], size[0], 3), np.uint8)
            img[:, : (i * 2) % size[0]] = 255
            w.write(img)
    return path


def test_writer_and_reader_resample(tmp_path):
    p = _write(tmp_path / "a.mp4", n=30, fps=30.0)
    info = probe(p)
    assert info.width == 64 and info.height == 48
    frames = list(iter_frames(p, fps_target=10, resize_width=32))
    assert 9 <= len(frames) <= 11
    assert frames[0].frame.shape[1] == 32
    assert [f.frame_idx for f in frames] == list(range(len(frames)))
    assert frames[1].timestamp > frames[0].timestamp


def test_max_frames_and_image_folder(tmp_path):
    p = _write(tmp_path / "b.mp4", n=20)
    assert len(list(iter_frames(p, max_frames=5))) == 5
    folder = tmp_path / "imgs"
    folder.mkdir()
    for i in range(4):
        cv2.imwrite(str(folder / f"{i:03d}.png"), np.full((10, 20, 3), i * 40, np.uint8))
    frames = list(iter_frames(folder))
    assert len(frames) == 4 and frames[2].frame.shape == (10, 20, 3)


def test_resize_keep_aspect():
    img = np.zeros((100, 200, 3), np.uint8)
    assert resize_keep_aspect(img, 100).shape == (50, 100, 3)
    assert resize_keep_aspect(img, 0).shape == img.shape


def test_valid_fps_treats_unknown_camera_rates_as_zero():
    assert _valid_fps(30.0) == 30.0
    assert _valid_fps(-1.0) == 0.0  # what some webcams report
    assert _valid_fps(0) == 0.0
    assert _valid_fps(None) == 0.0
    assert _valid_fps(90000.0) == 0.0


class _FakeCamera:
    def __init__(self, n: int) -> None:
        self.n = n
        self.released = False

    def read(self):
        if self.n <= 0:
            return False, None
        self.n -= 1
        return True, np.zeros((48, 64, 3), np.uint8)

    def release(self) -> None:
        self.released = True


def test_live_frames_have_wall_clock_timestamps_and_respect_max_frames():
    cam = _FakeCamera(50)
    packets = list(_iter_live(cam, fps_target=0.0, resize_width=32, max_frames=10))
    assert [p.frame_idx for p in packets] == list(range(10))
    stamps = [p.timestamp for p in packets]
    assert all(t >= 0 for t in stamps) and stamps == sorted(stamps)
    assert packets[0].frame.shape[1] == 32
    assert cam.released


def test_live_frames_are_throttled_to_the_target_rate():
    # an instant camera at a 1 fps target: only the first frame falls inside the first second
    packets = list(_iter_live(_FakeCamera(200), fps_target=1.0, resize_width=0, max_frames=0))
    assert len(packets) == 1
