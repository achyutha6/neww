"""FastAPI service.

Endpoints
---------
``POST /analyze/photo``     one photo (multipart ``file``) -> people, objects, relations, description, image
``POST /analyze/video``     upload a video (multipart ``file``) -> ``{"job_id"}``; processed in the background
``POST /analyze/sample``    analyse a bundled synthetic video (``?scenario=tea|medicine&variant=normal``)
``GET  /jobs/{id}``         status and progress
``GET  /jobs/{id}/result``  JSON: activity events, interactions, VLM results, feedback timeline, task status
``GET  /jobs/{id}/video``   annotated MP4
``GET  /jobs/{id}/audio/{name}``  spoken feedback file
``GET  /health``, ``GET /version``
``WS   /stream``            send JPEG frames (binary), receive JSON results per frame

Run: ``uvicorn hbu.app.api:app --host 0.0.0.0 --port 8000``
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse

from hbu import __version__
from hbu.app.service import ProcessingTimeout, analyze_video, ensure_samples, settings_overrides
from hbu.config import Config, load_config
from hbu.factory import build_pipeline
from hbu.records import open_records
from hbu.safety.config import safety_config
from hbu.synthetic import SCENARIOS, sample_names, scenario_task
from hbu.utils.logging import setup_logging

log = logging.getLogger(__name__)

MAX_FRAMES_IN_RESULT = 5000


@dataclass
class Job:
    id: str
    status: str = "queued"  # queued | running | done | failed
    progress: float = 0.0
    frames: int = 0
    created: float = field(default_factory=time.time)
    run_dir: Path | None = None
    error: str | None = None
    result: dict[str, Any] | None = None
    video_path: Path | None = None
    upload_path: Path | None = None
    source_name: str = ""  # file name or sample name, for the stored record (never the video)
    kind: str = "upload"  # upload | sample

    def public(self) -> dict[str, Any]:
        return {
            "job_id": self.id,
            "status": self.status,
            "progress": round(self.progress, 3),
            "frames": self.frames,
            "error": self.error,
            "created": self.created,
        }


class JobStore:
    def __init__(self, cfg: Config, work_dir: Path) -> None:
        self.cfg = cfg
        self.work_dir = work_dir
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.runner = threading.Semaphore(1)  # one analysis at a time keeps CPU hosts responsive

    def create(self) -> Job:
        job = Job(id=uuid.uuid4().hex[:12])
        job.run_dir = self.work_dir / job.id
        with self.lock:
            self.jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, f"Unknown job {job_id}")
        return job

    def cleanup(self) -> None:
        ttl = self.cfg.app.job_ttl_s
        now = time.time()
        with self.lock:
            old = [j for j in self.jobs.values() if now - j.created > ttl and j.status in ("done", "failed")]
            for j in old:
                if j.run_dir and j.run_dir.exists():
                    shutil.rmtree(j.run_dir, ignore_errors=True)
                if j.upload_path and j.upload_path.exists():
                    j.upload_path.unlink(missing_ok=True)
                del self.jobs[j.id]

    def keep_record(self, job: Job, data: dict[str, Any]) -> str | None:
        """Requirement 11: keep the analysis as a JSON record (labels and text only)."""
        try:
            if not safety_config(self.cfg).records.save_analyses:
                return None
            return open_records(self.cfg).save_analysis(data, job.source_name or job.id, job.kind)
        except (OSError, ValueError) as exc:
            log.warning("Could not save the analysis record: %s", exc)
            return None

    def run(self, job: Job, source: Path, cfg: Config) -> None:
        def progress(n: int, total: int, _ctx: Any) -> None:
            job.frames = n
            job.progress = min(0.99, n / total) if total and total > 0 else 0.0

        with self.runner:
            job.status = "running"
            try:
                result, data = analyze_video(cfg, source, job.run_dir, progress, cfg.app.max_processing_s)
                if len(data.get("frames", [])) > MAX_FRAMES_IN_RESULT:
                    data.pop("frames")  # very long videos: keep the response small
                data["record_id"] = self.keep_record(job, data)
                job.result = data
                job.video_path = result.video_path
                job.progress = 1.0
                job.status = "done"
            except ProcessingTimeout as exc:
                job.status, job.error = "failed", str(exc)
            except Exception as exc:  # report any failure to the client
                log.exception("Job %s failed", job.id)
                job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
            finally:
                if job.upload_path and job.upload_path.exists():
                    job.upload_path.unlink(missing_ok=True)


def create_app(cfg: Config | None = None, live: Any = None, env_file: Path | None = None) -> FastAPI:
    cfg = cfg or load_config()
    setup_logging(cfg.logging.level)
    work_dir = Path(tempfile.gettempdir()) / "hbu_jobs"
    work_dir.mkdir(parents=True, exist_ok=True)
    store = JobStore(cfg, work_dir)
    app = FastAPI(
        title="HBU Assistive API",
        version=__version__,
        description="Human behaviour understanding for assistive systems (tea-making demo).",
    )
    app.add_middleware(CORSMiddleware, allow_origins=cfg.app.cors_origins, allow_methods=["*"], allow_headers=["*"])
    app.state.store = store
    app.state.cfg = cfg

    def job_cfg(task: str | None, prompt_mode: str | None) -> Config:
        return cfg.updated(settings_overrides(task=task, prompt_mode=prompt_mode))

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "jobs": len(store.jobs)}

    @app.get("/version")
    def version() -> dict[str, Any]:
        return {
            "version": __version__,
            "vlm_backends": cfg.vlm.backends,
            "detector": cfg.detector.model,
            "default_task": cfg.assist.active_task,
        }

    app.state.photo_models = None  # (estimate, detect), loaded on the first photo

    @app.post("/analyze/photo")
    async def analyze_photo_route(file: UploadFile = File(...)) -> dict[str, Any]:
        """One photo (requirement 1, Q11): people with IDs, skeleton, posture, objects, relations, a short
        description and the annotated image. Analysed in memory, never saved."""
        from hbu.photo import IMAGE_EXTENSIONS, analyze_photo, load_models

        ext = Path(file.filename or "photo.jpg").suffix.lower()
        if ext not in IMAGE_EXTENSIONS:
            raise HTTPException(415, f"Unsupported image type {ext}; allowed: {list(IMAGE_EXTENSIONS)}")
        data = await file.read(cfg.app.max_upload_mb * 2**20 + 1)
        if len(data) > cfg.app.max_upload_mb * 2**20:
            raise HTTPException(413, f"The photo is larger than {cfg.app.max_upload_mb} MB")
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "The file could not be read as an image")
        if app.state.photo_models is None:
            perf = safety_config(cfg).performance
            app.state.photo_models = load_models(cfg, perf.pose_model, perf.detector_model)
        estimate, detect = app.state.photo_models
        return analyze_photo(img, cfg, estimate, detect, max_labels=cfg.overlay.max_object_labels)

    @app.post("/analyze/video")
    async def analyze(
        file: UploadFile = File(...), task: str | None = Form(None), prompt_mode: str | None = Form(None)
    ) -> dict[str, str]:
        store.cleanup()
        name = file.filename or "upload.mp4"
        ext = Path(name).suffix.lower()
        if ext not in cfg.app.allowed_extensions:
            raise HTTPException(415, f"Unsupported file type {ext}; allowed: {cfg.app.allowed_extensions}")
        limit = cfg.app.max_upload_mb * 1024 * 1024
        job = store.create()
        upload = work_dir / f"{job.id}{ext}"
        size = 0
        with open(upload, "wb") as fh:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    fh.close()
                    upload.unlink(missing_ok=True)
                    store.jobs.pop(job.id, None)
                    raise HTTPException(413, f"File larger than {cfg.app.max_upload_mb} MB")
                fh.write(chunk)
        cap = cv2.VideoCapture(str(upload))
        readable = cap.isOpened() and cap.read()[0]
        cap.release()
        if not readable:
            upload.unlink(missing_ok=True)
            store.jobs.pop(job.id, None)
            raise HTTPException(400, "The file is not a readable video")
        job.upload_path = upload
        job.source_name, job.kind = Path(name).name, "upload"
        threading.Thread(target=store.run, args=(job, upload, job_cfg(task, prompt_mode)), daemon=True).start()
        return {"job_id": job.id}

    @app.post("/analyze/sample")
    def analyze_sample(
        variant: str = Query("normal"), scenario: str = Query("tea"), task: str | None = Query(None)
    ) -> dict[str, str]:
        if scenario not in SCENARIOS or variant not in SCENARIOS[scenario][1]:
            raise HTTPException(400, f"Unknown sample {scenario}/{variant}; choose from {sample_names()}")
        store.cleanup()
        name = f"{scenario}_{variant}"
        samples = ensure_samples(cfg, (name,))
        job = store.create()
        job.source_name, job.kind = f"sample {name}", "sample"
        # the sample's own routine by default: its label overrides (e.g. bottle -> pill_bottle) depend on it
        job_c = job_cfg(task or scenario_task(scenario), None)
        threading.Thread(target=store.run, args=(job, samples[name], job_c), daemon=True).start()
        return {"job_id": job.id}

    @app.get("/jobs/{job_id}")
    def job_status(job_id: str) -> dict[str, Any]:
        return store.get(job_id).public()

    @app.get("/jobs/{job_id}/result")
    def job_result(job_id: str) -> dict[str, Any]:
        job = store.get(job_id)
        if job.status != "done":
            raise HTTPException(409, f"Job is {job.status}")
        return job.result or {}

    @app.get("/jobs/{job_id}/video")
    def job_video(job_id: str) -> FileResponse:
        job = store.get(job_id)
        if job.status != "done" or not job.video_path or not Path(job.video_path).is_file():
            raise HTTPException(404, "No annotated video for this job")
        return FileResponse(job.video_path, media_type="video/mp4", filename=f"{job_id}_annotated.mp4")

    @app.get("/jobs/{job_id}/audio/{name}")
    def job_audio(job_id: str, name: str) -> FileResponse:
        job = store.get(job_id)
        path = (job.run_dir / "audio" / Path(name).name) if job.run_dir else None
        if path is None or not path.is_file():
            raise HTTPException(404, "No such audio file")
        return FileResponse(path)

    @app.get("/jobs/{job_id}/vlm_log")
    def job_vlm_log(job_id: str) -> FileResponse:
        job = store.get(job_id)
        path = (job.run_dir / cfg.vlm.log_file) if job.run_dir else None
        if path is None or not path.is_file():
            raise HTTPException(404, "No VLM log for this job")
        return FileResponse(path, media_type="application/x-ndjson")

    @app.websocket("/stream")
    async def stream(ws: WebSocket, task: str | None = None, annotate: int = 0) -> None:
        await ws.accept()
        scfg = cfg.updated({**settings_overrides(task=task, audio=False), "perception": {"mode": "real"}})
        pipe = build_pipeline(scfg, annotate=bool(annotate))
        pipe.start(None, None)
        t0 = time.monotonic()
        idx = 0
        try:
            while True:
                data = await ws.receive_bytes()
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    await ws.send_json({"error": "could not decode JPEG frame"})
                    continue
                ctx = await asyncio.to_thread(pipe.process_frame, frame, idx, time.monotonic() - t0)
                payload: dict[str, Any] = ctx.to_dict(compact=True)
                payload["feedback"] = [f.to_dict() for f in ctx.feedback]
                payload["task"] = ctx.task.to_dict() if ctx.task else None
                if annotate:
                    ok, buf = cv2.imencode(".jpg", pipe.annotate(frame, ctx))
                    payload["annotated_jpeg"] = base64.b64encode(buf.tobytes()).decode() if ok else None
                await ws.send_json(payload)
                idx += 1
        except WebSocketDisconnect:
            pass
        finally:
            pipe.finish()
            pipe.close()

    add_live_routes(app, cfg, live, env_file)
    return app


# ---------------------------------------------------------------------- live fall monitor
LIVE_PAGE = Path(__file__).with_name("live_page.html")
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def add_live_routes(app: FastAPI, cfg: Config, live: Any = None, env_file: Path | None = None) -> None:
    """/live/*: the fall monitor (webcam or video file), its MJPEG stream and controls.
    The monitor is created on first use (``live`` injects one for tests)."""
    lock = threading.Lock()

    def monitor() -> Any:
        with lock:
            if getattr(app.state, "live", None) is None:
                from hbu.live.monitor import LiveMonitor

                app.state.live = live or LiveMonitor(cfg, env_file=env_file)
            return app.state.live

    app.state.live = live

    @app.post("/live/start")
    def live_start(source: str = Query("0"), time_scale: float = Query(1.0, gt=0, le=100)) -> dict[str, Any]:
        if not source.isdigit() and not source.startswith("synthetic:"):
            path = Path(source)
            if path.suffix.lower() not in VIDEO_EXTS or not path.is_file():
                allowed = ", ".join(sorted(VIDEO_EXTS))
                msg = f"Source must be a camera index, synthetic:<scenario> or a video file ({allowed})"
                raise HTTPException(400, msg)
        try:
            return monitor().start(source, time_scale)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/live/stop")
    def live_stop() -> dict[str, Any]:
        m = monitor()
        m.stop()
        return m.status()

    @app.get("/live/status")
    def live_status() -> dict[str, Any]:
        return monitor().status()

    @app.post("/live/cancel")
    def live_cancel(source: str = Query("button")) -> dict[str, Any]:
        return monitor().cancel(source[:40])

    @app.post("/live/where/{name}")
    def live_where(name: str) -> dict[str, Any]:
        """'Where are my keys?' (N3): the last place seen, only from recent relations above the threshold."""
        try:
            return monitor().where(name[:40])
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/live/test-alarm")
    def live_test_alarm() -> dict[str, Any]:
        m = monitor()
        m.test_alarm()
        return m.status()

    # ------------------------------------------------------------------ task assistant (same camera)
    # Q3: routines are dormant in the app; the routes exist only with tasks.routines_in_app (tests, tools).
    # Continuous live analysis (no routine) starts with the webcam and is reported in /live/status.
    if safety_config(cfg).tasks.routines_in_app:

        @app.get("/task/routines")
        def task_routines() -> dict[str, Any]:
            from hbu.assist.task_guidance import list_routines

            out = {}
            for rid, r in list_routines(cfg.path(cfg.assist.tasks_dir)).items():
                steps = [{"id": s.id, "title": s.title, "optional": s.optional} for s in r.steps]
                out[rid] = {"title": r.title, "steps": steps}
            return out

        @app.post("/task/start")
        def task_start(routine: str = Query(...)) -> dict[str, Any]:
            try:
                return monitor().start_task(routine)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc

        @app.post("/task/stop")
        def task_stop() -> dict[str, Any]:
            return monitor().stop_task()

        @app.get("/task/status")
        def task_status() -> dict[str, Any]:
            return monitor().task_status()

    @app.get("/behaviour/status")
    def behaviour_status() -> dict[str, Any]:
        """Current activity in context, sitting / computer / phone / still minutes, prompts, today."""
        return monitor().behaviour_status()

    @app.get("/behaviour/history")
    def behaviour_history(days: int = 7) -> dict[str, Any]:
        """Daily activity records (labels and durations only) for the last ``days`` days."""
        m = monitor()
        return {"days": m.behaviour_history(max(1, min(days, 90))), "saved": m.behaviour_status().get("records_saved")}

    @app.get("/live/stream")
    async def live_stream(request: Request) -> StreamingResponse:
        m = monitor()
        period = 1.0 / max(1.0, m.scfg.live.stream_fps)

        async def frames():
            last = None
            while not await request.is_disconnected():
                jpg = m.jpeg()
                if jpg is not None and jpg is not last:
                    last = jpg
                    head = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n"
                    yield head.encode() + jpg + b"\r\n"
                await asyncio.sleep(period)

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/live/siren.wav")
    def live_siren() -> Response:
        from hbu.alerts.siren import siren_wav

        return Response(siren_wav(), media_type="audio/wav")

    @app.get("/live/page")
    def live_page() -> HTMLResponse:
        return HTMLResponse(LIVE_PAGE.read_text(encoding="utf-8"))

    add_setup_routes(app, cfg, monitor)
    from hbu.app.client_api import add_client_routes

    add_client_routes(app, cfg, monitor)


# ---------------------------------------------------------------------- first-run wizard / system check
WHOLE_BODY = {"head": (0,), "shoulders": (5, 6), "hips": (11, 12), "knees": (13, 14), "feet": (15, 16)}


def body_visibility(pose: Any, min_conf: float = 0.3) -> list[str]:
    """Body parts not visible (empty list = the whole body is in view)."""
    if pose is None:
        return list(WHOLE_BODY)
    return [part for part, idx in WHOLE_BODY.items() if not any(pose[i][2] >= min_conf for i in idx)]


def add_setup_routes(app: FastAPI, cfg: Config, monitor: Any) -> None:
    """/setup/*: camera list and preview, speaker test, system check. The preview pauses the
    monitor (the camera can only be opened once); /live/start resumes it."""
    from hbu.live.camera import CameraSource, frame_quality

    preview: dict[str, Any] = {"index": None, "cam": None}
    lock = threading.Lock()
    last_check: dict[str, Any] = {}
    check_file = cfg.path(cfg.output.dir) / "system_check.json"

    def release() -> None:
        if preview["cam"] is not None:
            preview["cam"].release()
        preview.update(index=None, cam=None)

    def pause_monitor() -> None:
        m = monitor()
        if any(th.is_alive() for th in m._threads):
            m.stop()

    @app.get("/setup/cameras")
    def setup_cameras(max_index: int = Query(4, ge=0, le=9)) -> dict[str, Any]:
        with lock:
            pause_monitor()
            release()
            m = monitor()
            found = []
            for i in range(max_index + 1):
                lv = m.scfg.live
                cam = CameraSource(i, lv.camera_backend, lv.frame_width, lv.frame_height, lv.camera_warmup_frames)
                if cam.open():
                    ok, _, _ = cam.read()
                    if ok:
                        found.append(i)
                cam.release()
            return {"cameras": found}

    @app.get("/setup/preview")
    def setup_preview(index: int = Query(0, ge=0, le=9)) -> dict[str, Any]:
        """One annotated frame: is the whole body in view, is the image usable?"""
        from hbu.live.draw import draw_skeleton

        with lock:
            pause_monitor()
            m = monitor()
            lv = m.scfg.live
            if preview["index"] != index:
                release()
                cam = CameraSource(index, lv.camera_backend, lv.frame_width, lv.frame_height, lv.camera_warmup_frames)
                if not cam.open():
                    raise HTTPException(404, f"Camera {index} cannot be opened (in use, unplugged or blocked).")
                preview.update(index=index, cam=cam)
            ok, img, _ = preview["cam"].read()
            if not ok:
                release()
                raise HTTPException(503, f"Camera {index} gives no picture.")
            persons = m.estimator.estimate(img)
            out = img.copy()
            for p in persons:
                if p.pose is not None:
                    draw_skeleton(out, p.pose, (80, 200, 80))
            best = max(persons, key=lambda p: p.bbox.area, default=None)
            missing = body_visibility(None if best is None else best.pose, m.scfg.fall.min_keypoint_conf)
            okj, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 75])
            return {
                "image": base64.b64encode(buf.tobytes()).decode() if okj else None,
                "people": len(persons),
                "whole_body": best is not None and not missing,
                "missing": missing,
                "quality": frame_quality(img, lv.dark_mean, lv.blocked_std),
            }

    @app.post("/setup/release")
    def setup_release() -> dict[str, bool]:
        with lock:
            release()
        return {"released": True}

    @app.post("/setup/test-sound")
    def setup_test_sound() -> dict[str, Any]:
        """Two seconds of siren, then a spoken sentence, on this computer's speakers."""
        from hbu.app.system_check import audio_state

        m = monitor()
        m.player.play(m.alarm.siren_path, loop=True)
        time.sleep(2.0)
        m.player.stop()
        m._speak_server("This is the test of the fall monitor voice.")
        return {"played": True, "audio": audio_state()}

    @app.post("/setup/system-check")
    def setup_system_check(index: int | None = Query(None, ge=0, le=9), apply: bool = Query(True)) -> dict[str, Any]:
        from hbu.app.settings_store import save_local_settings
        from hbu.app.system_check import run_system_check

        with lock:
            m = monitor()
            was_running = any(th.is_alive() for th in m._threads)
            spec = m.source_spec
            if index is not None:
                pause_monitor()
                release()
            result = run_system_check(cfg, m.scfg, index)
            rec = result.get("camera", {}).get("recommended")
            if apply and rec:
                save_local_settings(
                    cfg, {"live": {"pose_imgsz": rec["pose_imgsz"], "max_process_fps": rec["max_process_fps"]}}
                )
                result["applied"] = True
            last_check.clear()
            last_check.update(result)
            check_file.parent.mkdir(parents=True, exist_ok=True)
            check_file.write_text(json.dumps(result, indent=1), encoding="utf-8")
            if index is not None and was_running and spec is not None:
                m.reload_settings()
                m.start(spec)
            return result

    @app.get("/setup/system-check")
    def setup_last_check() -> dict[str, Any]:
        if not last_check and check_file.is_file():
            last_check.update(json.loads(check_file.read_text(encoding="utf-8")))
        return last_check or {"warnings": [], "time": None}

    @app.post("/setup/reload")
    def setup_reload(start: bool = Query(True)) -> dict[str, Any]:
        """Apply saved settings (camera, names, timers): rebuild and restart the monitor."""
        with lock:
            release()
            m = monitor()
            m.reload_settings()
            if start:
                return m.start(str(m.scfg.live.camera_index))
            return m.status()


app = create_app()
