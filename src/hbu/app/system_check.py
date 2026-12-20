"""System check for the client PC: camera speed and image, sound, sleep and privacy settings.

``run_system_check`` measures how fast the pose model runs on frames from the chosen camera
and picks a safe pose input size and processing rate (frame skip), and warns about low
light, a blocked camera, muted or very low sound, sleep settings that would stop the
monitor, and Windows camera privacy settings. Every probe fails soft: an unknown value is
reported as unknown, never as OK.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from typing import Any

SLEEP_RE = re.compile(r"Current (AC|DC) Power Setting Index:\s*0x([0-9a-fA-F]+)")


# ---------------------------------------------------------------------- Windows settings
def camera_privacy() -> str | None:
    """A warning when Windows blocks desktop apps from using the camera."""
    if sys.platform != "win32":
        return None
    import winreg

    base = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam"
    checks = [(winreg.HKEY_LOCAL_MACHINE, base), (winreg.HKEY_CURRENT_USER, base),
              (winreg.HKEY_CURRENT_USER, base + r"\NonPackaged")]  # fmt: skip
    for hive, key in checks:
        try:
            with winreg.OpenKey(hive, key) as k:
                value, _ = winreg.QueryValueEx(k, "Value")
        except OSError:
            continue
        if str(value).lower() == "deny":
            return (
                "Windows camera privacy blocks the camera: Settings > Privacy & security > Camera > "
                "turn on 'Camera access' and 'Let desktop apps access your camera'."
            )
    return None


def parse_sleep(text: str) -> dict[str, int]:
    return {m.group(1): int(m.group(2), 16) for m in SLEEP_RE.finditer(text)}


def sleep_settings() -> dict[str, int] | None:
    """Seconds until the PC sleeps (0 = never), on mains (AC) and battery (DC)."""
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.run(
            ["powercfg", "/query", "SCHEME_CURRENT", "SUB_SLEEP", "STANDBYIDLE"],
            capture_output=True, text=True, timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    values = parse_sleep(out)
    return values or None


def audio_state() -> dict[str, Any] | None:
    """Default speaker: {"muted": bool, "volume": 0..1}, or None when it cannot be read."""
    if sys.platform != "win32":
        return None
    try:
        return _audio_state_com()
    except Exception:  # no audio device, COM not available
        return None


def _audio_state_com() -> dict[str, Any]:
    from ctypes import POINTER, c_float, c_uint, c_void_p
    from ctypes.wintypes import BOOL, DWORD

    import comtypes
    from comtypes import CLSCTX_ALL, COMMETHOD, GUID, HRESULT, IUnknown

    class IAudioEndpointVolume(IUnknown):
        _iid_ = GUID("{5CDF2C82-841E-4546-9722-0CF74078229A}")
        _methods_ = [
            COMMETHOD([], HRESULT, "RegisterControlChangeNotify", (["in"], c_void_p)),
            COMMETHOD([], HRESULT, "UnregisterControlChangeNotify", (["in"], c_void_p)),
            COMMETHOD([], HRESULT, "GetChannelCount", (["out"], POINTER(c_uint))),
            COMMETHOD([], HRESULT, "SetMasterVolumeLevel", (["in"], c_float), (["in"], POINTER(GUID))),
            COMMETHOD([], HRESULT, "SetMasterVolumeLevelScalar", (["in"], c_float), (["in"], POINTER(GUID))),
            COMMETHOD([], HRESULT, "GetMasterVolumeLevel", (["out"], POINTER(c_float))),
            COMMETHOD([], HRESULT, "GetMasterVolumeLevelScalar", (["out"], POINTER(c_float))),
            COMMETHOD([], HRESULT, "SetChannelVolumeLevel", (["in"], c_uint), (["in"], c_float),
                      (["in"], POINTER(GUID))),
            COMMETHOD([], HRESULT, "SetChannelVolumeLevelScalar", (["in"], c_uint), (["in"], c_float),
                      (["in"], POINTER(GUID))),
            COMMETHOD([], HRESULT, "GetChannelVolumeLevel", (["in"], c_uint), (["out"], POINTER(c_float))),
            COMMETHOD([], HRESULT, "GetChannelVolumeLevelScalar", (["in"], c_uint), (["out"], POINTER(c_float))),
            COMMETHOD([], HRESULT, "SetMute", (["in"], BOOL), (["in"], POINTER(GUID))),
            COMMETHOD([], HRESULT, "GetMute", (["out"], POINTER(BOOL))),
        ]  # fmt: skip

    class IMMDevice(IUnknown):
        _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
        _methods_ = [
            COMMETHOD([], HRESULT, "Activate", (["in"], POINTER(GUID), "iid"), (["in"], DWORD, "ctx"),
                      (["in"], c_void_p, "params"), (["out"], POINTER(POINTER(IUnknown)), "iface")),
        ]  # fmt: skip

    class IMMDeviceEnumerator(IUnknown):
        _iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
        _methods_ = [
            COMMETHOD([], HRESULT, "EnumAudioEndpoints", (["in"], DWORD), (["in"], DWORD),
                      (["out"], POINTER(c_void_p))),
            COMMETHOD([], HRESULT, "GetDefaultAudioEndpoint", (["in"], DWORD, "flow"), (["in"], DWORD, "role"),
                      (["out"], POINTER(POINTER(IMMDevice)), "device")),
        ]  # fmt: skip

    comtypes.CoInitialize()
    try:
        enum = comtypes.CoCreateInstance(
            GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}"), IMMDeviceEnumerator, CLSCTX_ALL
        )
        device = enum.GetDefaultAudioEndpoint(0, 1)  # render, multimedia
        iid = IAudioEndpointVolume._iid_
        volume = device.Activate(iid, CLSCTX_ALL, None).QueryInterface(IAudioEndpointVolume)
        return {"muted": bool(volume.GetMute()), "volume": round(float(volume.GetMasterVolumeLevelScalar()), 2)}
    finally:
        comtypes.CoUninitialize()


# ---------------------------------------------------------------------- camera
def recommend(fps_by_size: dict[int, float]) -> dict[str, Any]:
    """Pose input size and processing rate from the measured pose FPS (per input size).
    The largest size that still gives >= 4 fps wins; processing is capped at 80 % of it."""
    ok = {s: f for s, f in fps_by_size.items() if f >= 4.0}
    size = max(ok) if ok else min(fps_by_size)
    fps = fps_by_size[size]
    return {
        "pose_imgsz": int(size),
        "max_process_fps": float(max(2.0, min(10.0, round(fps * 0.8, 1)))),
        "measured_fps": round(fps, 1),
        "too_slow": fps < 2.0,
    }


def measure_camera(cfg, index: int, scfg, seconds_per_size: float = 4.0) -> dict[str, Any]:
    """Grab frames from the camera, time the pose model at two input sizes, check the image."""
    from hbu.live.camera import CameraSource, frame_quality
    from hbu.pose.estimator import YoloPoseEstimator

    lv = scfg.live
    cam = CameraSource(index, lv.camera_backend, lv.frame_width, lv.frame_height, lv.camera_warmup_frames)
    if not cam.open():
        return {"camera_ok": False, "warnings": [f"Camera {index} cannot be opened (in use, unplugged or blocked)."]}
    try:
        frames = []
        for _ in range(10):
            ok, img, _ = cam.read()
            if ok:
                frames.append(img)
        if not frames:
            return {"camera_ok": False, "warnings": [f"Camera {index} gives no picture."]}
        quality = [q for q in (frame_quality(f, lv.dark_mean, lv.blocked_std) for f in frames[-3:]) if q]
        fps_by_size: dict[int, float] = {}
        persons = 0
        for size in (416, 320):
            est = YoloPoseEstimator(cfg.updated({"perception": {"imgsz": size}}))
            est.estimate(frames[0])  # warm-up (model load)
            n, t0 = 0, time.perf_counter()
            while time.perf_counter() - t0 < seconds_per_size:
                ok, img, _ = cam.read()
                persons = max(persons, len(est.estimate(img if ok else frames[-1])))
                n += 1
            fps_by_size[size] = n / (time.perf_counter() - t0)
        h, w = frames[-1].shape[:2]
        rec = recommend(fps_by_size)
        warnings = list(dict.fromkeys(quality))
        if rec["too_slow"]:
            warnings.append(f"This PC is slow for the pose model ({rec['measured_fps']} fps): detection may be late.")
        sizes = {k: round(v, 1) for k, v in fps_by_size.items()}
        return {"camera_ok": True, "resolution": f"{w}x{h}", "fps_by_size": sizes,
                "people_seen": persons, "recommended": rec, "warnings": warnings}  # fmt: skip
    finally:
        cam.release()


def run_system_check(cfg, scfg, index: int | None = None) -> dict[str, Any]:
    """Everything; ``index`` None skips the camera measurement (e.g. while monitoring)."""
    warnings: list[str] = []
    result: dict[str, Any] = {"time": time.strftime("%Y-%m-%d %H:%M:%S")}
    privacy = camera_privacy()
    if privacy:
        warnings.append(privacy)
    sleep = sleep_settings()
    result["sleep_s"] = sleep
    if sleep is None:
        warnings.append("Could not read the sleep settings: make sure this PC never goes to sleep while monitoring.")
    elif sleep.get("AC", 0) > 0:
        warnings.append(
            f"The PC goes to sleep after {sleep['AC'] // 60} min on mains power: monitoring stops while it sleeps. "
            "Settings > System > Power > Sleep: set 'Never'."
        )
    audio = audio_state()
    result["audio"] = audio
    if audio is None:
        warnings.append("Could not read the speaker settings: use 'Test speakers' to check the siren is audible.")
    elif audio["muted"]:
        warnings.append("The speakers are MUTED: the alarm siren and voice will not be heard.")
    elif audio["volume"] < 0.3:
        warnings.append(f"The speaker volume is low ({int(audio['volume'] * 100)} %): turn it up for the alarm.")
    if index is not None:
        cam = measure_camera(cfg, index, scfg)
        result["camera"] = cam
        warnings += cam.get("warnings", [])
    result["warnings"] = warnings
    return result
