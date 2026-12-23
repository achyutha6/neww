# Progress log

Flagship scenario: **making tea** (applied from Phase 1 onward; see docs/PLAN.md).
Environment: Windows 11, Python 3.12.10, CPU only (no CUDA), no git, no Docker, no system
ffmpeg (H.264 comes from imageio-ffmpeg). All numbers below were produced by the commands
shown; **every activity/task number is SYNTHETIC** (simulated tea sessions with simulated
perception) because no real labelled clips exist yet.

## Phase 1: setup, architecture, schemas — done
- Built: src-layout package `hbu`, `pyproject.toml`, pinned `requirements.txt`, `CLAUDE.md`,
  typed config (`configs/default.yaml` → `hbu/config.py`, `HBU_SECTION__KEY` env overrides),
  `schemas.py`, video I/O (resampling, resize, folder/webcam/file, H.264 writer with mp4v
  fallback), logging (plain/JSON), stage timer, `Pipeline` with stage ABCs, `run_video.py`.
- Tea-scene simulator `hbu/synthetic/` (scripted sessions, 5 variants: normal, skip_step,
  out_of_order, no_sugar, rushed; seeded randomisation of layout/timing/stir radius) and
  renderer; `scripts/make_synthetic_video.py` writes `data/samples/tea_<variant>.mp4` +
  `.gt.json`. Replaces the "moving rectangles" video of the original plan.
- Run: `python scripts/make_synthetic_video.py` then
  `python scripts/run_video.py --source data/samples/tea_normal.mp4`.
- Not done: no real royalty-free sample video was downloaded (slow network, and the
  synthetic scene covers the demo); `docs/RECORDING_GUIDE.md` describes recording real ones.

## Phase 2: detection, tracking, hand pose — done
- YOLOv8n + ByteTrack wrapper (`model.track(persist=True)`), optional YOLO-World behind
  `detector.open_vocab.enabled`, editable label vocabulary (bottle/vase → kettle, bowl →
  container), `TrackManager` (history, velocity, normalised speed, ghost persistence,
  fallback IoU tracker, stride extrapolation), MediaPipe hands, geometric pose labels
  (open/fist/pinch/point), hand→person association, optional YOLOv8-pose, synthetic
  perception stage, auto mode (synthetic when a sidecar exists), overlay.
- Installed MediaPipe is **1.3.0, which has no legacy `mp.solutions`**; the Tasks
  `HandLandmarker` (VIDEO mode) is used, with the model downloaded to `models/`.
- Hands with no detected person are kept as `FrameContext.free_hands`. They were silently
  dropped before; this matters for close-up/egocentric video.
- Verified: `pytest -m slow` (real YOLOv8n detects persons with track IDs on
  `ultralytics/assets/bus.jpg`; MediaPipe Tasks runs) — 2 passed.

## Phase 3: interaction analysis — done
- Spatial relations, HOI scoring (fingertip contact, grasp-point fit, pose, overlap, motion
  coupling; one held object per hand), YAML "using" cues (kettle above cup, spoon in cup,
  cup near face), motion features incl. autocorrelation periodicity + circularity
  (stirring), hysteresis `InteractionTracker` with start/change/end events, overlay lines.
- `python scripts/debug_interactions.py --synthetic normal` gives the kettle timeline
  near → touching → holding → using (pouring) → holding → touching → near → ended, with no flicker.
- Limitations: 2-D image geometry only (no depth: a hand in front of an object looks like
  contact); occlusion is handled only by ghost tracks.

## Phase 4: activity recognition — done
- `configs/activities.yaml`: pouring, adding_ingredient, stirring, drinking,
  picking_up_object, placing_object, idle (cues, evidence strings, phrases).
- Window features (fixed named vector), rule engine with evidence, RandomForest classifier,
  hybrid fusion + minimum-duration smoothing → `ActivityEvent` segments.
- `python scripts/build_dataset.py`: 11,577 training windows from 100 simulated sessions
  (20 seeds × 5 variants), 3,072 held-out test windows (30 sessions); 0 real windows.
- `python scripts/train_classifier.py`: grouped 5-fold CV (by session) accuracy 0.985,
  macro-F1 0.985 — **SYNTHETIC**; the simulator is clean and consistent, so this says
  little about real video.
- Fixed: `WindowDataset.load` re-decompressed the whole `.npz` for every row (out of memory).

## Phase 5: VLM + adaptive prompts — done
- Backends: Anthropic (Claude `claude-opus-5-5`, effort low, server-side refusal fallback,
  typed error handling; SDK 2.17.0), local SmolVLM (transformers, optional install), Mock;
  fallback chain. Keyframe buffer (Laplacian sharpness + near-duplicate rejection), trigger
  policy (interaction/activity change, low confidence, refresh, cooldown, or every-N
  baseline), adaptive prompt builder (relevant entities, prioritised facts, 5 templates incl.
  tea `task_step_check`, token budget, static baseline), async engine with cache, JSON
  parsing, fusion, proxy-name confirmation, `vlm_log.jsonl`.
- The mock never raises confidence or confirms names (it cannot see the image).
- Fixed: the Anthropic availability check imported the SDK before looking for a key,
  adding ~5–12 s to the first call on this machine.
- `python scripts/compare_prompts.py`: adaptive 13 calls, ~395 approx tokens per prompt; static
  13 calls, ~117 tokens. Only the mock answered, so no VLM accuracy is claimed.
- Not done: no real VLM was run (no `ANTHROPIC_API_KEY`; SmolVLM not downloaded at this
  connection speed). The code paths are unit-tested with fakes.

## Phase 6: assistive feedback + tea guidance — done
- `configs/tasks/make_tea.yaml` (+ brush_teeth, take_medicine_reminder), task state
  machine (activity, transfer, relation and alt evidence; missed / out-of-order /
  done-late / optional), object guidance ("The spoon is on your left", viewpoint-aware),
  safety rules (hot kettle/cup moved fast, sharp objects, hot item left behind), feedback
  manager (priority, cooldown with preemption, de-duplication, quiet mode, verbosity), TTS
  chain pyttsx3 → gTTS → silent (non-blocking, to files), describer, caption bar + live
  checklist overlay, strings per language.
- Demo `python scripts/run_video.py --source data/samples/tea_normal.mp4` (synthetic
  perception, mock VLM, CPU): 580 frames at 18.8 FPS incl. overlay and H.264 writing (earlier
  runs on the same laptop measured 25–31 FPS; it varies with load); all 5 steps done in order;
  9 messages, each with a pyttsx3 WAV; 0 duplicates; 6 distinct messages held back by the
  cooldown and 1 by the descriptive rate limit.
- After the Phase 7 evaluation, activity-proven steps complete when the activity *ends*
  ("Done: pouring water" at 9.3 s, after pouring) instead of mid-activity. A correction and the
  finish message at the end of a routine are now one message.
- Variants: skip_step reports "It looks like you skipped: stirring."; out_of_order gives the
  correction at 6.1 s and later marks pour done_late; rushed raises the hot-kettle alert at 3.5 s.
- Fixed: "serve" (putting the cup down) was matched when the *spoon* was put down near the
  cup; object evidence now counts only held objects.

## Phase 7: app, evaluation, docs — done
- FastAPI (`/analyze/video`, `/analyze/sample`, `/jobs/*`, `/health`, `/version`,
  `WS /stream`) and Streamlit UI (Upload, Live Webcam snapshot, Task Mode with Make Tea
  default and the checklist beside the video plus a time slider, Settings, Results).
- Verified live: uvicorn `/health` + `/version` OK; an `/analyze/sample?variant=out_of_order`
  job finished with issues [out_of_order, done_late] and a 2.3 MB annotated video;
  Streamlit `/_stcore/health` ok; headless AppTest ran the sample analysis in the UI with
  no errors and the checklist complete.
- Evaluation `python scripts/evaluate.py` (SYNTHETIC; full tables in docs/EVALUATION.md):
  per-frame activity accuracy rules 0.631 / classifier 0.932 / hybrid 0.914 (0.731 without
  centre alignment) on 25 held-out sessions; tea step detection 115/115, 0 false completions,
  skipped and out-of-order steps detected in 5/5 sessions each; feedback recall 0.667 /
  precision 0.667 on the fully annotated session, no repeats; 20.17 vs 46.55 VLM calls/min
  (event-triggered vs 1 Hz); real perception 223 ms/frame on CPU. VLM answer accuracy: not
  measured (mock only). Real clips: none.
- Fixes from the evaluation: centre-aligned segments, step completion at activity end,
  combined final message, warm-up excluded from latency timing, the suppression count counts each
  message once, precision reported only for the fully annotated session.
- Docs: README, ARCHITECTURE, EVALUATION, RECORDING_GUIDE, user_study_template, PAPER_DRAFT
  (citations marked [VERIFY]), DEPLOYMENT; figures in docs/figures/. CI: `.github/workflows/ci.yml`
  (ruff + fast tests + coverage); not executed on GitHub (no git here), same commands pass locally.
- Tests: 92 fast tests pass (`python -m pytest -q`, 86 % line coverage), 2 slow real-model tests
  pass (`-m slow`), `ruff check .` clean.
- Limitations: see docs/EVALUATION.md (synthetic-only, no real VLM, untuned fusion, 2-D
  geometry, load-dependent speed).

## Local run on Windows — done (2026-12-06)
- Built: `run_local.ps1` / `run_local.bat`, which start FastAPI (127.0.0.1:8000) and Streamlit
  (localhost:8501) in the background, wait for both health checks and open the browser.
  `stop_local.ps1` / `stop_local.bat` stop them. Also added `.env.example`; `.env` and
  `.env.*` are ignored by git and Docker.
- Launcher behaviour:
  - It drops `HF_TOKEN`; nothing is deployed.
  - The VLM is the offline mock unless `ANTHROPIC_API_KEY` is set. Key values are never printed.
  - Logs go to `outputs\logs\`.
- OpenCV conflict fixed: `opencv-python`, `opencv-contrib-python` and `-headless` were all
  installed into the same `cv2` folder. Only headless is kept now; the same cleanup was added
  to the Dockerfile, CI and the README setup.
- Verified locally:
  - The API: `/health`, `/version`, sample jobs (normal: all 5 steps; skip_step: missed stirring).
  - Video upload with real perception: 167 s for 614 frames.
  - Audio and video downloads, and `WS /stream` (30/30 frames).
  - The UI driven headlessly with AppTest, both in-process and against the live API: Task Mode checklist, Results tab with audio and VLM prompts.
  - Webcam index 0 via `run_video.py --source 0`: 2.2–3.2 FPS end to end.
  - 96 fast tests and 2 slow tests pass; ruff is clean.
- Fixed:
  - **Webcam timestamps.** The webcam reported FPS -1, so frame timestamps were negative
    (0, -1, -2 s …) and the MP4 used fps -1. Live sources now get wall-clock timestamps and
    time-based throttling.
  - **Stray `None` in the UI.** Streamlit "magic" rendered `None` after every analysis.
  - **Synthetic samples through the API.** In API mode the UI uploaded them without their
    ground-truth sidecar, so they ran on real perception. They now use `/analyze/sample`.
  - **Remote Results tab.** Audio and the VLM log are now downloaded; added `GET /jobs/{id}/vlm_log`.
  - **Missing full stops.** Spoken sentences now always end with punctuation.
  - **Launcher hang.** The launcher hung when its output was piped; the services no longer inherit its handles.
- Not verified: clicking through the UI in a real browser (it was driven with Streamlit's
  AppTest on the same script); the browser-camera snapshot tab (needs a browser and camera
  permission); audible playback (WAV files were produced and served).
- Limitation: activity windows are counted in frames (20 frames at an assumed 15 fps). Live
  processing runs at about 2–4 FPS, so a live window covers about 5–10 s instead of about 1.3 s.

## Take-medicine scenario — done (2026-12-07)
- Built: routine `configs/tasks/take_medicine_reminder.yaml` (pour water from a jug → take one
  pill → drink), simulator `hbu/synthetic/medicine_scenario.py` (variants normal, forgot_pill,
  double_dose; jug and pill bottle carry COCO labels vase/bottle), activity `taking_pill`
  (feature `hand_near_face`: an empty hand at the face), objects `jug` and `pill_bottle`.
  Generic routine features:
  - `object_overrides`: per-routine label mapping, so `bottle` means pill bottle only while this routine runs;
  - `repeat_message`: a second-dose safety alert, also after the routine has finished;
  - `finish_with_issues_message`: no "Medicine taken. Well done." after a missed pill or a second dose.
- Integration: samples `data/samples/medicine_*.mp4`; UI sample list (switches Task Mode to the
  medicine routine); `POST /analyze/sample?scenario=medicine&variant=...`; `run_video.py` picks
  the routine from a sample's sidecar. Spoken names use spaces ("pill bottle").
- Run: `python scripts/run_video.py --source data/samples/medicine_double_dose.mp4`, or the UI
  "Synthetic session → medicine double dose".
- Classifier retrained on tea + medicine: 16,359 windows from 160 sessions, grouped CV macro-F1
  0.985 (SYNTHETIC).
- Evaluation (`python scripts/evaluate.py`, 2026-12-07 18:51, SYNTHETIC; section G of
  docs/EVALUATION.md):
  - Medicine per-frame accuracy: rules 0.674, classifier 0.939, hybrid 0.940.
  - Steps detected 40/40, 0 false completions, 0 false issues.
  - Forgotten pill detected in 5/5 sessions; second dose alerted in 5/5, 1.6–1.9 s after the pill reached the mouth.
  - Tea after retraining: hybrid 0.914 (unchanged), classifier 0.929 (was 0.932), steps 115/115.
- Fixed while building it: the repeat guard first required 2 s between completion and a new
  segment, which missed the double dose in a rule-only check; it is now 1 s. A test
  covers a flickering label.
- Tests: 111 fast (15 new in `tests/test_medicine.py`, incl. end-to-end pipeline runs on all three
  sessions) + 2 slow pass; ruff clean. Verified live:
  - All three medicine samples through the running API (correct steps, correction, safety alert, audio).
  - The UI driven headlessly with AppTest (routine switched to Take medicine, checklist, warning).
  - The annotated video (labels "jug? (vase)", "pill bottle? (bottle)", medicine checklist).
- Limitations:
  - No real medicine clips.
  - Other hand-to-mouth gestures could look like taking a pill.
  - A water bottle reads as the pill bottle with COCO.
  - The alert comes after the second pill reaches the mouth.
  - `brush_teeth` is still an unsimulated example routine.

## Phase 8: deployment — prepared, waiting for the Hugging Face token
- Built: `Dockerfile` (python:3.12-slim, because the pinned numpy/pandas need ≥ 3.11; CPU torch,
  libgl/ffmpeg/espeak-ng, non-root uid 1000, healthcheck, demo assets baked at build time),
  `.dockerignore`, `docker-compose.yml`, `deploy/start.sh` (FastAPI :8000 + Streamlit :7860),
  `deploy/huggingface/` (Space card with `sdk: docker`, `deploy.py`, `deploy.sh`), `render.yaml`,
  `deploy/nginx.conf`, `.gitattributes` (LF for shell scripts), docs/DEPLOYMENT.md.
- Validated without Docker (not installed here): every build step run natively
  (`make_synthetic_video.py`, `build_dataset.py --no-real`, `train_classifier.py`,
  `prefetch_models.py` fetched both weight files); both services started with the same flags
  as `start.sh`; scripts have LF endings; secret scan of the repository found no keys.
  `start.sh` itself was not run (no bash on this machine). The real image build happens on
  Hugging Face.
- Remaining: run `deploy/huggingface/deploy.py` with an HF write token, wait for the build,
  then a smoke test against the public URL.

## Fall monitoring, stage 1/4: pose + fall state machine — done (2026-12-11)
- `hbu/pose/`: `PoseEstimator` (YOLOv8n-pose with track ids; `MockPoseEstimator`), COCO-17 geometry, time-based features (torso angle, body-centre drop, drop speed, keypoint motion, horizontal speed; in body heights, real-time seconds). Weights: `scripts/prefetch_models.py` -> `models/yolov8n-pose.pt`.
- `hbu/safety/`: per-person `FallMonitor`: MONITORING -> POSSIBLE_FALL -> CONFIRMED_DOWN -> CHECK_IN 10 s -> PRE_ALARM 30 s -> ALARM 60 s; RECOVERED (3 s stable upright), CANCELLED_BY_USER (re-checks after 120 s still down), PERSON_LOST (countdown continues). Thresholds: `configs/safety.yaml`.
- Possible injury indicators (no movement, repeated failed rises, hand at head/chest/hip, crawling, no response) halve the countdown; wording never claims a diagnosis.
- `hbu/synthetic/skeleton.py`: 14 SYNTHETIC skeleton scenarios (8 falls, 6 hard negatives: stumble, chair, lying down slowly, bending, kneeling, walking out).
- Tests: `tests/test_fall.py` + `tests/test_pose.py` (47, fake clock, each scenario at 3 and 15 fps). Every hard negative gives no alarm; all falls escalate as specified. Full fast suite: 158 passed.
- Fixed: the drop speed was measured from the oldest sample in the window (about 3x too slow); it now starts where the drop began.
- Limitations: SYNTHETIC only; a 2-D view (falls toward the camera are foreshortened); the person must be seen standing first; a fast deliberate lie-down looks like a fall; at 3 fps a 0.5 s stumble can be missed entirely.
- Not wired into the pipeline, UI or alarm outputs yet (stage 2).

## Fall monitoring, stage 2/4: live monitor, alarm, email alerts — done (2026-12-11)
- `scripts/live_monitor.py` + `run_live.bat`: webcam 0 (DirectShow), capture + processing threads, newest frame only (dropped frames counted), auto-reconnect with backoff, too-dark/blocked warnings, pose-model warm-up; `--source file.mp4|synthetic:<scenario> --time-scale N` (clock acceleration, logged and shown everywhere); `--test-email`. Ultralytics runs with `YOLO_OFFLINE=1` (no online checks or analytics).
- API: `/live/start|stop|status|cancel|test-alarm|stream` (MJPEG), `/live/page`, `/live/siren.wav`, `/alerts/test-email`. UI tab "Live Monitor" (stream, big state and countdown, I am OK, test alarm, test email, event log); other tabs unchanged.
- Alarm (`hbu/live/alarm.py`): spoken check-in/warning (offline pyttsx3; browser speech optional), red banner, siren made in code (`hbu/alerts/siren.py`, winsound + browser), repeats until cancel/recovery, `siren_max_s`. Cancel: button, key `c`/Space (console and browser), both arms raised for 2 s.
- Email (`hbu/alerts/email_sink.py`): SMTP STARTTLS/SSL, settings only from `.env`, several recipients; ALARM email with snapshot, "still down" every N min, "resolved"; one escalation per incident; disk outbox (no addresses stored), retry with backoff, worker thread (never blocks the alarm); clear wrong-credential message. JSONL log `outputs/alerts/alerts.jsonl` always on.
- Tests: `tests/test_live.py` (26) + `tests/test_alerts.py` (17), fake camera/clock + local fake SMTP server; full fast suite 201 passed; ruff clean.
- Demo: `run_live.bat --source synthetic:fall_still --time-scale 10` -> ALARM, 1 alert, snapshot (SYNTHETIC). Real webcam: 8.3 fps at 120 ms/frame, 1 person tracked (no fall performed).
- Limitations: no real email sent (no SMTP settings in .env yet); first start loads the pose model (~20-30 s); 2-D pose only; browser sound needs one click ("Enable sound").

## Fall monitoring, stage 3/4: body actions, samples, evaluation, stability — done (2026-12-11)
- `hbu/pose/actions.py`: standing/sitting/walking/lying_down/waving/bending/falling from rules + RandomForest (`scripts/train_body_actions.py`, SYNTHETIC skeletons) -> `ActivityEvent(domain="body")`; hand-object events keep `domain="hand_object"`. Shown per person in the live overlay, `/live/status` and the UI.
- Changed: "no response to the check-in" now also needs no visible movement (`respond_speed`), so a moving person alarms at the configured 60 s; gesture cancel uses each wrist vs its own shoulder, tolerating 0.5 s dropouts.
- `data/samples/falls/*.json` (12 SYNTHETIC scenarios with ground truth; `scripts/make_fall_samples.py`), playable with `run_live.bat --source <json> --time-scale 10`.
- `evaluate.py` section H (`--falls-only`), SYNTHETIC: alarm precision 1.0 / recall 1.0 (120 runs), delay vs timer 0.37 s mean, 0/50 false alarms on hard negatives, body-action accuracy rules 0.920 / classifier 0.988 / hybrid 0.986. Scripted scenarios: matches the specification, not real-world accuracy. Real clips: `data/labeled/falls/` (none yet), guide in docs/FALL_RECORDING_GUIDE.md.
- Stability (REAL camera 0, 5 min unattended, `scripts/stability_test.py`): 9.86 fps mean (cap 10), min 9.4; CPU 80 % of 8 cores; memory 514.5 -> 515.9 MB (+1.4 MB).
- README section "Fall monitor (live)". Tests: 224 fast pass; ruff clean.

## Fall monitoring, stage 4/4: one-click Windows installer — done (2026-12-11)
- `scripts/build_installer.ps1` -> `dist/HBU_Setup.exe` (IExpress: no Inno Setup / 7-Zip here) + `dist/HBU_Portable.zip` ("Start HBU Monitor.bat"), 481.6 / 481.8 MB, SHA-256 in `dist/SHA256SUMS.txt`. Payload: app, models, Python 3.12 runtime, offline wheelhouse = exact lock of the tested .venv (`installer/requirements-lock.txt`, CPU torch, headless OpenCV). The build downloads wheels once; the install never does.
- `installer/install.ps1`: per-user `%LOCALAPPDATA%\HBU`, venv `--no-index --no-deps`, import check + `scripts/self_check.py`, Desktop/Start Menu shortcuts, Apps & features entry, logs; repair keeps .env, `configs/*.local.*`, logs, outputs (changed configs backed up). `uninstall.ps1` asks before deleting logs/alert history/settings.
- `hbu.app.launcher` (watchdog, 127.0.0.1, Streamlit stats off, YOLO_OFFLINE), `client_ui.py` (Live Monitor, 5-step wizard: camera preview + whole-body check, speakers, name/room/timers, email + test email, system check + auto-start), `system_check.py` (pose FPS -> imgsz/frame rate, light/blocked, mute/volume, sleep, camera privacy), `/setup/*` API. User settings live in `configs/safety.local.yaml`.
- Docs: `docs/client/` QUICK_START (SmartScreen), CAMERA_PLACEMENT, USER_GUIDE, TROUBLESHOOTING, PRIVACY_AND_CONSENT, LIMITATIONS, ACCEPTANCE_TEST, LICENSES (Ultralytics AGPL-3.0); THIRD_PARTY_LICENSES.md generated from metadata. `dist/HBU_Sandbox.wsb` (no network).
- `scripts/verify_installer.ps1`: 19/19 PASS (silent install 2.8 min with dead proxy + --no-index, repair, test email + accelerated fall demo vs `scripts/fake_smtp_server.py`, launcher 127.0.0.1 + watchdog restart, clean uninstall). Tests: 238 fast pass; ruff clean.
- Fixed: PS 5.1 treated native stderr as errors; bootstrap did not forward options; `setup.cmd` needs `.\` when NoDefaultCurrentDirectoryInExePath is set. A debug run accidentally did one default install into the real %LOCALAPPDATA%\HBU; it was removed with its uninstaller.
- Not verified: other PCs/Windows 10, other webcams, the Windows Sandbox run, antivirus/SmartScreen behaviour, real SMTP providers, the interactive double-click path (only /Q mode).

## Merge: tea / brush teeth / take medicine + fall monitor in one project, one camera — 2026-12-11
- Compared with `hbu-assistive1`: nothing only-old, 130 identical, 15 newer here (docs/MERGE_NOTES.md); backups `..\hbu-current-before-merge.zip`, `..\hbu-old-before-merge.zip`, originals of every changed file in `archive\merge_backup\current\`.
- Added brush-teeth simulation + `brushing_teeth` activity + samples, retrained the activity classifier (SYNTHETIC CV 0.983); `hbu/live/task_lane.py`: the three routines on the fall monitor's frames (shared pose, scaled windows, 5 fps, detection every 2nd frame), paused during any fall episode; `/task/*` API.
- New client dashboard (`client_ui.py` + `dashboard.py`, 6 lazy tabs, WCAG AA palette, screenshots `docs/figures/ui_*.png` via headless Edge); launcher keeps the VLM offline; ports configurable.
- Step 0: interrupted verifications were console windows (Windows Terminal) being closed; verify now runs windowless.
- evaluate.py A-K (SYNTHETIC except K): fall P/R 1.0, 0/50 hard-negative alarms; brush hybrid 0.957, skipped step 5/5; tea hybrid 0.904; task lane needs ~4-5 fps for tea.
- Live (REAL, this laptop): camera run 5 min fall lane 4.56 fps (min 3.59), task lane 1.22 fps (backs off), memory +12.5 MB; video benchmark fall 7.9 -> 4.4 fps with tasks.
- Tests: 288 fast + 3 slow pass; ruff clean. Installer rebuilt; verification result in dist/verify_report.txt.
- Limits: live tea guidance too slow on this laptop; all accuracy SYNTHETIC; no real falls or routine clips.

## Task-lane tuning, licence, email, folder cleanup: 2026-12-11 (evening)
- Detection and hand intervals in real time (`perception.detect_interval_s`, `hands.interval_s`). The simulated perception now honours them, so their accuracy cost could be measured: evaluate.py section L (SYNTHETIC).
- Finding: the earlier "detect every 2nd lane frame" (0.4 s) misses stirring (tea 12/15). The lane now detects on every lane frame.
- Per-routine rate cap `tasks.routine_fps`: brush and medicine at 2 fps (still 9/9 and 6/6 correct), tea at 5. Optional `max_cpu_share` cap, off by default (dropping frames costs accuracy). Trade-off table: docs/ARCHITECTURE.md.
- REAL, this laptop (another HBU in the background): fall lane 4.9 fps with tea and 7.7 fps with medicine; tea at detector 320 px: 4.05 task fps (real spoon accuracy untested).
- The fall lane is never paused or throttled for routines. New test: alarm time identical while a slow threaded routine runs.
- Licence decision (academic, AGPL-3.0 kept) in docs/client/LICENSES.md. Gmail app-password steps in CAREGIVER_GUIDE.
- `hbu-assistive\hbu-assistive` (old configs, caches, a 1.1 GB .venv, no source) moved to `archive\nested_hbu-assistive` (32,802 files, nothing deleted).
## Behaviour layer from the project abstract: 2026-12-12
- New `hbu/live/behaviour.py`: activities in context (`using_phone`, `working_at_computer`, `reading`) from a 3 s object scan (YOLOv8n 320 px, ~33 ms); time patterns (sitting, computer, phone, stillness); smart reminders (45 / 50 / 30 min, quiet hours, never during routines or fall checks); prolonged inactivity check (30 min) with caregiver note and optional email (queued after fall emails).
- Daily activity records (`outputs/records`, labels and durations only, live camera only) and the note "less active than usual" (against at least 3 previous days).
- API `/behaviour/status`, `/behaviour/history`; UI: Behaviour card, Activity chip, new History tab (stacked chart plus table).
- Fix found by the tests: stillness now measured as the largest displacement in 2 s, so back-and-forth movement counts.
- Benchmark (REAL, this laptop): fall lane alone 8.7 fps with the scan on (8.6-9.1 before); memory +50 MB.
- docs/REQUIREMENTS_TRACE.md maps every point of the abstract to its code, evidence and limits. Tests: 308 fast pass.

## Email removed (owner's decision): 2026-12-12
- The alarm is local only: siren, voice, red screen; alert log `outputs/alerts/alerts.jsonl` plus one snapshot per alarm. Nobody outside the room is contacted.
- Deleted `src/hbu/alerts/email_sink.py` and `scripts/fake_smtp_server.py`. Removed the Setup "Email" step (now 4 steps), the "Send test email" buttons, the email health chip, `POST /alerts/test-email`, `live_monitor.py --test-email`, the email helpers in `settings_store.py` and the SMTP keys in `.env.example`.
- Every changed or deleted file was first copied to `archive/merge_backup/email_removal/`. Old `alerts.email/retry/timeout` keys are still accepted (ignored), so older `safety.local.yaml` files load.
- The behaviour inactivity note is shown on the dashboard only. `verify_installer.ps1` now checks the alert log, the snapshot and that no outbox exists, instead of the fake SMTP server.
- Docs updated (README, ARCHITECTURE, REQUIREMENTS_TRACE, paper and abstract, all client guides). The existing `.env` files were not touched (they may still contain SMTP lines, now unused).
- Tests: 294 fast pass (16 email-only tests removed, 2 added); ruff clean.

## IEEE paper and alarm wording: 2026-12-13
- `paper/ieee/`: IEEEtran conference paper (`main.tex`, `refs.bib` with 26 checked references, `figures/`), TikZ architecture and fall state machine, pgfplots charts from the evaluation output, 4 tables; `paper/HBU_IEEE_paper_overleaf.zip` for Overleaf. Not compiled locally (no LaTeX installed); checked statically.
- Fix: after the email removal the alarm still said "Help has been alerted" / "I will call for help"; now "Alarm sounding. Get help now, or press I AM OK" and "I will sound the alarm in N seconds" (dashboard, voice, banner). Originals in `archive/merge_backup/alarm_wording/`. 294 tests pass.
- `scripts/ui_screenshots.py` also captures the behaviour card and the History tab (stub data). The installed HBU still has the old alarm wording until the installer is rebuilt and re-run.

## Reinstall with corrected alarm wording; paper reframed: 2026-12-13
- A third false message was found in the alarm snapshot banner ("help is being alerted"); now "someone needs to help now" (originals in archive/merge_backup/alarm_wording/*.v2).
- verify_installer.ps1: the demo check now requires exactly one alarm and one incident in the alert log (a slow PC can legitimately reach the 10-minute "still down" reminder during the accelerated demo).
- Installer rebuilt 12:39 (SHA-256 in dist/SHA256SUMS.txt), every verification check passed (shortcuts skipped: real install present), reinstalled 13:34. Installed app: camera monitoring, 3 routines, behaviour layer, no email code, route or settings; fall demo through the installed code gives ALARM, one alert-log entry and one snapshot.
- Paper (paper/ieee) reframed around human behaviour understanding; routines named beverage preparation, medication intake and oral hygiene.

## React client replaces the Streamlit dashboard: 2026-12-13
- `frontend/` (React 19 + TypeScript + Vite, no UI framework; ~84 kB gzipped) built into `src/hbu/app/web`, served by the API at `/app/` (`/` redirects). Seven tabs: Live monitor, Routines, History, Video analysis, Setup, System check, Help. Inline SVG icons, WCAG AA status colours, Space = I am OK.
- New `hbu/app/client_api.py`: `/settings` (GET/POST, timer validation), `/setup/finish`, `/samples`, `/guides`. Launcher starts only the API and opens `http://localhost:8000/app/`; installer, verify script and docs updated. The Streamlit code stays for developers but is no longer launched.
- Tests: 299 Python (5 new for the client API and serving), 16 Vitest (status logic; run from an upper-case `C:\` path). Screenshots `docs/figures/ui_*.png` from the real client against a stub API; checked against the real API (all routes, sample analysis with results and annotated video).
- Installer rebuilt 14:39 (SHA-256 in dist/SHA256SUMS.txt), every verification check passed (shortcuts skipped: real install present; new check: React client served at /app/), reinstalled 14:50. Installed app: camera monitoring, React client at http://localhost:8000/app/, no Streamlit process, no email.

## Moving to another laptop: 2026-12-13
- `START_HBU.cmd` (+ `scripts/start_hbu.ps1`): finds Python 3.12 (bundled runtime, py launcher, PATH; else winget), creates or repairs `.venv` (a copied, broken one is renamed), installs only missing packages from the lock file (offline from the bundled wheelhouse, else online; `--no-deps --no-compile` like the installer), checks models and the web client, starts the launcher on 8000/8100/8200.
- `MAKE_TRANSFER_ZIP.cmd` (+ `scripts/make_transfer_zip.py`): `..\hbu-assistive-transfer.zip` (~510 MB) with wheelhouse and Python runtime; never `.env`, `*.local.*`, `outputs\`, `.venv`, `archive`, `build`, `dist`; aborts if a private file slipped in. Tests: `tests/test_transfer.py` (26).
- Checked by unzipping into an empty folder: fresh offline setup 6.6 min, then the app started on 8100 with Setup first and the camera untouched, next to the running installation.

## Client requirements, Step 1: video analysis without a routine (C1, video part): 2026-12-20
- Video analysis (React) no longer has "Routine to follow" and sends no routine; `assist.active_task` defaults to `''` (`configs/default.yaml`, `config.py`). Routine code, the Routines tab, sample sessions and `run_video.py` on synthetic samples (routine read from the sidecar) are unchanged.
- Tests updated, not removed: `test_config` and `test_app` (version, WebSocket stream) now expect no default routine; the stream test still checks `?task=make_tea`. Fast 325 passed, slow 3 passed, Vitest 16 passed, ruff clean.
- Hand check: a copy of `tea_normal.mp4` without its sidecar, real models, no routine: 1 activity (idle), 0 prompts. The same clip with `--task make_tea` gave 1 activity (idle), 1 prompt, and before this change `--task ""` also gave idle and 0 prompts, so the change does not cause it. The drawn SYNTHETIC clip gives the real detector little to find; a real recording is needed to judge activities.
- Not changed in this step: the Streamlit developer UIs (`ui.py`, `client_ui.py`) still default to make_tea; the installed HBU in AppData is not updated.

## Client requirements, Step 2: "unclear" instead of guessing (requirement 8): 2026-12-20
- Low fused score, or hands seen in < `activity.min_hand_visible` (0.5) of a window, gives `unclear` (activities.yaml `fallback`), said as "The activity is unclear."; `idle` now needs hands seen and resting. Before, hidden hands or an empty scene came out as confident idle.
- `hand_visible` is computed per window outside `feature_names`, so the trained classifier is unchanged. Descriptions name an object only if detected (and a proxy name only once confirmed); new neutral phrases for pouring, adding, stirring, drinking; "pouring water" no longer claims water.
- "unclear" is recorded in descriptions only, never a spoken or on-screen prompt; the VLM is asked for a description, not to verify "unclear". Unclear is drawn light grey in figures and the UI.
- Evaluation reports `unclear_rate` and `accuracy_decided` (unclear counts as wrong in accuracy). Quick run, SYNTHETIC: all accuracies identical before/after, unclear rate 0.000 (simulated sessions never hide the hands). docs/EVALUATION.md not regenerated.
- Fixed a Step 1 side effect: evaluate.py and compare_prompts.py relied on make_tea as the default; they now name it.
- Tests: 5 new or updated (activity, assist, vlm). Full run: ruff clean, fast 330 passed, slow 3 passed, Vitest 16 passed. CLAUDE.md test rule: full suite after every step; fall checks and >= 4 fps after Steps 6, 7, 8, 9, 11.

## Client requirements, Step 3: text summary of a video analysis (requirement 10, C4): 2026-12-20
- New `hbu/assist/summary.py`: one paragraph per analysis from recorded facts only: length, SYNTHETIC note, activities in order (repeats merged, idle/unclear left out of the sequence), objects seen >= `assist.summary_min_object_s` (1 s), idle time, unclear time (and "hands not visible" when that was the cause), routine steps done and missed when a routine ran.
- Object names follow the Step 2 rule: a guessed name (bottle taken for the kettle) is given by its detector label until confirmed; an activity names its held object only if that object was seen steadily. Words per activity: `summary` / `summary_generic` in activities.yaml; sentences in strings/en.yaml.
- `Pipeline.run` stores it as `video_summary` in log.json and the job result; Video analysis shows it at the top of the results.
- Hand check: tea_normal / tea_skip_step (SYNTHETIC) paragraphs match their timelines (skip_step: "4 of 5 steps done. Missed: Stir the tea."). The drawn clip with real models: "unclear for 35 s ... hands not visible", idle 4 s, matching its segments.
- No scene labels ("preparing food") until the Step 15 definitions. Tests: tests/test_summary.py (5) + pipeline check; ruff clean, fast 335, slow 3, Vitest 16 passed.

## Client requirements, Step 4: records for 30 days with CSV export (requirement 11, Q9): 2026-12-20
- New `hbu/records.py`: each finished video analysis -> `outputs/records/analyses/analysis_<time>_<id>.json` (headline, summary, activities, objects, observations, prompts, routine steps; file name only, never the video, images or per-frame log). Live camera event log -> `events_YYYY-MM-DD.jsonl` next to the daily `activity_*.json`.
- Clean-up of records older than `records.keep_days` (30; 0 = keep) at app start, once a day while monitoring, after each save and when the setting changes. Only files whose names match `analysis_…json`, `events_YYYY-MM-DD.jsonl`, `activity_YYYY-MM-DD.json` directly in those two folders are deleted, dated by name; nothing else.
- API: `GET /records`, `/records/analyses/{id}`, `/records/events/{day}`, `/records/export.csv` (activities, observations, prompts; formula-safe cells); `keep_days` in `/settings` (saved to safety.local.yaml). History: "Saved records" card (list, details, live log per day, CSV download, keep-days setting); Video analysis notes "saved".
- Disclaimer corrected: "No video is recorded" (was "Nothing is recorded"). Tests: tests/test_records.py (8); conftest keeps relative record folders in temp dirs. ruff clean, fast 343, slow 3, Vitest 16; real outputs/records and *.local.* untouched.

## Webcam opening made robust: 2026-12-21
- Cause found: the installed HBU already opened with DirectShow; it failed only while the camera itself was off (since then it reports camera ok). Its fallback was OpenCV's default backend only (the "index out of range" FFmpeg lines), and the first frames were used as they came.
- `CameraSource` (hbu/live/camera.py) now tries, on Windows, `live.camera_backend` first, then DSHOW, MSMF, default; discards `live.camera_warmup_frames` (5) frames; accepts a backend only after a usable frame (kept, not wasted); logs the backend; status gives `camera_backend` and, while reconnecting, `camera_error` (why each backend failed); the live page shows both.
- Reported only, unchanged: the ~66 s monitor restarts are the launcher watchdog (camera "reconnecting" > 60 s, checked every 5 s); "not enough matching points" is the ultralytics BoT-SORT camera-motion estimate in the pose tracker on featureless frames (harmless).
- Tests: tests/test_camera.py (7, fake capture). ruff clean, fast 350, slow 3, Vitest 16.

## Client requirements, Step 5: History in words (C3): 2026-12-21
- History shows an "In words" card above the chart and table: one paragraph for the chosen period (days monitored, total and longest day, time per activity group over all days, reminders and notes, "observations from the camera, not a diagnosis") and one per day (monitored time, time per activity group largest first, active share, reminders and notes; "not monitored" for empty days).
- Built in the browser (`dayText`, `periodText`, `minutesText` in frontend/src/status.ts) from the same rows as the table, so every number is a table value (an hour or more is also written as "1 h 30 min (90 min)"). The plan listed a server-side builder; client side avoids a second copy of the grouping.
- Tests: 2 new Vitest cases (exact wording, numbers match the table, no health words). ruff clean, fast 350, slow 3, Vitest 18.

## Client requirements, Step 6: compact fall panel and buzzer (C2, Q2, Q4, N2): 2026-12-21
- Buzzer from the first fall detection (`alarm.buzzer_from: possible_fall`; `alarm` = old behaviour), no time limit (`siren_max_s: 0`); test buzzer until "I AM OK" (`test_alarm_s: 0`). N2 (to be confirmed with the client): before the check-in it stops by itself when the person gets up (stumble or recovery); from check-in, warning or alarm on it is latched and only "I AM OK" (button, Space, both arms 2 s) stops it, even after the person stood up.
- Voice check-in and warning stay: a spoken message pauses the buzzer (one sound at a time on this PC) and the buzzer resumes after it. Stopping the monitor still silences it; a restart (watchdog, settings) resets the episode as before.
- Live page: compact fall panel when idle; large "I AM OK" while the buzzer sounds and during check-in, warning, person not visible and alarm; "BUZZER ON" panel when the person got up after the check-in.
- Tests: 8 new or updated in test_live.py (start at POSSIBLE_FALL, self-stop before check-in, stumble, latch, arms, buzzer_from, speech resume, test alarm), 2 Vitest. ruff clean, fast 357, slow 3, Vitest 20. Accelerated demo (SYNTHETIC fall_no_recovery, x10): POSSIBLE_FALL, CHECK_IN, PRE_ALARM, ALARM, 1 alert; buzzer on from CONFIRMED_DOWN (POSSIBLE_FALL too brief to poll) and latched from CHECK_IN.
- Fall-monitor speed NOT confirmed >= 4 fps: 2.73 fps (415 ms/frame) with the installed HBU running, laptop on battery at 18 % and CPU at 100 %; the pre-Step-6 code measured 3.15 fps in the same conditions, so the drop is the power state, not this change. Re-measure on mains power.

## Client requirements, Step 7: continuous live analysis without routines (C1 live part, Q3, Q12): 2026-12-21
- The live lane now runs without a routine (analysis mode, `TaskLane.start("")`): objects, hands, interactions, activities and descriptions at `tasks.analysis_fps` (3, frame skipping); it starts by itself in the background when a real webcam is monitored (`tasks.analysis`), stops with the monitor, and returns after a routine. Fall priority (pause during a fall check, back-off below `min_fall_fps`) unchanged. Its objects feed the behaviour layer (its own 3 s scan is idle meanwhile).
- Routines dormant (Q3): `tasks.routines_in_app: false` hides the `/task/*` routes; Routines tab and routine card removed; a "Live analysis" card (activity, hands, objects in view, speed, paused) and the description as the caption. Help text updated (also the Step 6 buzzer wording). Routine code and tests stay.
- Fixed: a stop while the analysis models were still loading could join an unstarted thread or leave an idle worker (stop counter in `TaskLane`).
- Tests: 7 new (analysis on a SYNTHETIC tea session, behaviour objects, fall pause, webcam only, never raises, follows the monitor, stop during start), routine API test updated; ruff clean, fast 363, slow 3, Vitest 20. Accelerated demo (SYNTHETIC): CHECK_IN 10 s, ALARM 60 s, 1 alert.
- Speed NOT yet confirmed >= 4 fps: with the installed HBU also watching the camera, fall alone 4.47 fps, with analysis 2.98 fps (tea video). A video file keeps video time, so the back-off (which uses the fall lane's own rate) cannot engage in this benchmark; on a webcam it does. Needs a measurement with the installed HBU stopped and on the webcam.

## Client requirements, Step 7b: the live analysis must never slow the fall monitor: 2026-12-21
- Hard gate (`task_lane._fall_gate`): the analysis pauses completely while the fall lane's rate over the last `tasks.gate_window_s` (10 s, real clock time, `LiveMonitor.fall_rate`) is below `min_fall_fps` (4) and resumes once it is >= `resume_fall_fps` (5). Live page: "Live analysis paused: keeping the fall monitor fast".
- Thread limit `tasks.analysis_threads` (2): torch's limit is per thread, so it is set in the analysis thread and took effect for the detector (2 threads; the fall lane kept 4). The MediaPipe hand model has no thread setting: not limited.
- Lighter analysis: `analysis_imgsz` 320 and detection on every `analysis_detect_every` (3rd) frame, tracked in between; `analysis_fps` back to 3 (2 did not help).
- Webcam, installed HBU stopped, mains, about 2 min (60 samples of 2 s): fall lane median 4.4 fps, min 3.0, only 75 % of samples >= 4 (target 90 %) although the gate paused the analysis in 29 of 60 samples; CPU 58 %. DSHOW, brightness 113. No objects or hands detected (cause unclear).
- Target NOT met on this laptop (i5-8350U, 4 cores, no GPU): `tasks.analysis` is now false by default (Live page and Help say so). Estimated minimum (not measured): a recent 6-core CPU or any CUDA GPU.
- Video benchmark with the installed HBU running (functional check only): fall 8.2 fps alone, 5.1 with the analysis (min 4.5, 100 % >= 4). Benchmark now reports the 2 s minimum and the shares.
- Tests: 6 new (gate 4/5 hysteresis, real-time fall rate, threaded lane never runs while slow, lighter analysis, thread limit per thread, off by default). Accelerated demo (SYNTHETIC): CHECK_IN 13.4 s, ALARM 63.4 s, 1 alert.

## Client requirements, Step 8: every visible object, live and offline (addition A): 2026-12-21
- `detector.all_classes: true` + `detector.exclude: []` (default.yaml): all 80 COCO classes (offline pipeline and lanes); `detector.conf` is the threshold. `pose.enabled: true`: analysed videos draw the skeleton; `overlay.max_object_labels: 12` caps the boxes (most confident first).
- Live: the object scan covers every class but `exclude` and person (`behaviour.scan_all_classes`), every `scan_interval_s` (1 s, was 3); labelled teal boxes on the live view (`show_boxes`, fresh for 2 scan periods, same cap). It uses the analysis's fall gate (pauses below 4 fps over 10 s, resumes at 5; "Object boxes paused" on the Live page) and its 2-thread detector limit.
- Tests: 8 new (tests/test_objects_live.py: settings, class ids with exclude, scan gate, fresh boxes and behaviour feed, scanner gate, live cap, video skeleton and cap; 1 slow: 79 classes). ruff clean, fast 376, slow 4, Vitest 20; fall/alarm 86 pass. Accelerated demo (SYNTHETIC): CHECK_IN 13.4 s, ALARM 63.4 s, 1 alert.
- Fall-monitor speed NOT confirmed (installed HBU running, about 36 % CPU, plus VS Code): benchmark fall lane with the 1 s scan 6.67 fps, min 4.96, 100 % >= 4; a later A/B under heavier load: scan off 4.51 / 4.84 fps, scan on 4.26 / 4.24 (about 55-60 % of 2 s samples >= 4 in both). Needs a webcam measurement with the installed HBU stopped.
- No real video in the project to show boxes and skeleton on real footage (SYNTHETIC renders have no detectable person); checked by unit tests only.
- Webcam (installed HBU stopped, mains, 60 samples of 2 s, defaults: scan on, analysis off): fall lane median 4.7 fps, min 2.9, only 73 % of samples >= 4; the gate paused the scan in 28 of 60; CPU 55 %. No object detected in any sample (phone, cup and book held up): cause unclear. The 4 fps rule is NOT met with the 1 s scan.

## Client requirements, Step 9: speed profiles (requirement 12, Q10): 2026-12-21
- `performance.profile: low | balanced | high` (configs/safety.yaml; presets in `safety/config.py` PROFILES): pose and detector model size (n/s/m), pose, scan and analysis input sizes, scan interval, analysis rate. A profile only fills values not set explicitly in safety.yaml or safety.local.yaml. Default `low` (this laptop): object scan back to every 3 s (1 s broke the 4 fps rule, Step 8).
- `scripts/live_merge_benchmark.py --profile NAME`. Benchmark `low` (tea video, installed HBU running): fall lane 6.45 fps, min 5.0, 100 % >= 4 with the 3 s scan; 5.0 fps, min 4.96, 100 % with the optional analysis. `balanced` / `high` NOT measured: their weights (yolov8s, yolov8m, yolov8s-pose) are not on this PC and are only downloaded on first use.
- Tests: tests/test_profiles.py (7). Webcam speed with `low` not re-measured (the installed HBU was kept running).

## Client requirements, Step 10: YOLO-World, optional (addition A): 2026-12-21
- `behaviour.open_vocab_scan` (off): a second live scan with YOLO-World for `detector.open_vocab.live_classes` (keys, wallet, cutting board, pan, pot, vegetables) every `open_vocab_interval_s` (6 s), same fall gate and thread limit; its boxes join the live view; a load failure shows on the Live page, the fall lane is unaffected. Offline videos: `detector.open_vocab.enabled` as before (its class list now also has these objects).
- NOT verified with the real model: the CLIP package and YOLO-World weights are not installed (internet needed once); keys and wallet are best-effort (N1). Tests: tests/test_open_vocab.py (4, with fakes).

## Client requirements, Step 11: better posture (requirement 3): 2026-12-21
- Pose model size from the speed profile (Step 9). Key-point smoothing (`live.keypoint_smoothing` 0.5, `KeypointSmoother`): the drawn skeleton and the body actions use smoothed points; a jump of more than 0.3 body heights is taken as is; the fall logic and the arm gestures keep the raw points (SYNTHETIC fall_still: same states at the same times with smoothing on and off).
- Partly visible bodies are stated: status `visibility` ("partly visible: hips and legs not visible") on the live view and the Live page; standing, sitting and walking become "unclear" when the hips or knees are not in view (no guessed "standing").
- Tests: tests/test_posture.py (4). ruff clean, fast 391, slow 4, Vitest 20; fall/alarm 53 pass; accelerated demo (SYNTHETIC): CHECK_IN 13.4 s, ALARM 63.4 s, 1 alert. Fall-lane cost of the smoothing: a few array operations per person (not measured separately).

## Client requirements, Step 12: reaching (requirement 5): 2026-12-22
- New body action "reaching": feature `arm_reach` (a straight arm pointing out or up, wrist far from the shoulder) and a rule after lying/bending; SYNTHETIC skeleton movement `reach` (shelf while standing, sideways, a cup while sitting) added as a no-alarm scenario; `models/body_action_clf.joblib` retrained (`scripts/train_body_actions.py`, seeds 0-19).
- SYNTHETIC body actions, unseen seeds 100-102 at 3 and 10 fps, hybrid: accuracy 0.986 before and after; reaching recall 1.00 (rules alone 0.78); waving 0.91 before and after; the "falling" body label 1.00 -> 0.96 (the label only; the fall alarm logic is separate and unchanged). Not measured on real people.
- Tests: tests/test_reaching.py (3), "reach" hard negative in tests/test_fall.py. ruff clean, fast 396, slow 4; accelerated demo (SYNTHETIC): CHECK_IN 13.4 s, ALARM 63.4 s, 1 alert.

## Client requirements, Step 13: object-to-object relations (addition B): 2026-12-22
- `hbu/perception/relations.py`: on (bottom edge in the top 35 % of a surface box, >= 60 % of the width over it), next to (similar height, gap <= 0.6 mean widths), near (centres within 2.5 object sizes); one box per name, persons left out, surfaces never "near"; each relation has a confidence, smoothed over scans (`RelationTracker`: reported from the 2nd sighting, at >= 0.55). Settings: `relations:` in configs/default.yaml.
- Live: relations of the latest scans in the status (`relations`) and as pills on the Live page; analysed videos: "Where things were: ..." in the summary (relations held >= 1 s).
- Limits: 2-D boxes only (no depth): "on" can be "in front of"; low-confidence relations are left out. Not measured on real scenes. Tests: tests/test_relations.py (5). ruff clean, fast 401, slow 4, Vitest 20.

## Client requirements, Step 14: searching, object finding, spoken locations (addition B): 2026-12-22
- `hbu/live/finder.py`: `ObjectFinder` keeps, per searchable object (`finder.objects`: keys, wallet, phone, N4), the last "on" / "next to" relations (Step 13) and the time; "Your keys are on the table, next to the wallet." only from relations seen within `recent_s` (300 s) above the threshold, otherwise "I can't find your keys." ("near" alone is not said).
- `SearchDetector`: PROPOSED searching definition (to be approved with Step 15's, Q5): within 20 s >= 2 reaching/bending, >= 3 s walking, >= 2 head turns. When it starts, the known locations are said (cooldown 120 s).
- "Find my things" card on the Live page: one "Where are my ...?" button per object (`POST /live/where/{name}`; no speech recognition, N3); Help card. `assist.output: speech | text | both` (Q8): speech uses the task voice, never during a fall check or alarm; text always shown.
- Keys and wallet need the optional YOLO-World scan (Step 10, not installed here): with it off they answer "I can't find ...". Tests: tests/test_finder.py (5). ruff clean, fast 406, slow 4, Vitest 20.

## Client requirements, Step 15: food-preparation activities and activity flow (requirement 7): 2026-12-22
- PROPOSED definitions (owner approval pending, Q5): docs/ACTIVITY_DEFINITIONS.md (cutting, mixing, cooking, searching). Rules in configs/activities.yaml; rule-only features (`groups`, `rule_pairs` in object_vocabulary.yaml: knife-food/board/table, spoon-cookware, cookware-heat), kept out of the classifier inputs (the trained activity classifier still loads); labels the classifier was never trained on are scored by the rules alone (`TemporalFusion.fuse`).
- SYNTHETIC cooking scene (`hbu/synthetic/cooking_scenario.py`): cutting -> mixing -> stirring -> cooking found in order on 3 seeds (short "adding something" segments between steps). Routine videos unchanged: SYNTHETIC frame accuracy 0.9401 before and after (tea 0.9268, medicine 0.9593, brush 0.9751; 2 seeds per variant); no food label appears in them.
- Video summary and Analyze page: "Activity flow: cutting → mixing → cooking." (handling, idle, unclear and segments < 2 s left out). Not checked on real video (Q6 pending); pan, pot and cutting board need YOLO-World.
- Tests: tests/test_food_prep.py (4), activity vocabulary test extended. ruff clean, fast 410, slow 4, Vitest 20.

## Client requirements, Step 16: assistance without routines (requirement 9, Q8): 2026-12-22
- Live: a light description of the activity and the objects in view (`LiveMonitor.describe`: body action or behaviour context, up to 4 scanned objects, the strongest relation; nothing for "unclear"), shown as the caption under the camera; works with the heavy analysis off.
- `assist.output: speech | text | both` now also governs the behaviour reminders (kept), the optional analysis voice and the video prompts (text drops audio, speech drops the text log). Speech always uses the task voice, never during a fall check or alarm.
- Tests: tests/test_assistance.py (3). ruff clean, fast 413, slow 4, Vitest 20.

## Client requirements, Step 17: single photo analysis (requirement 1, Q11): 2026-12-22
- `hbu/photo.py` + `POST /analyze/photo` (jpg, png, bmp, webp; size limit app.max_upload_mb): people with IDs (largest first), skeleton, still posture (standing, sitting, lying down, bending, reaching; movements are not claimed; legs not visible -> "unclear"), visibility, every object (detector.exclude respected), relations above the threshold, a short description and the annotated image. Analysed in memory, never saved. Models from the speed profile, loaded on the first photo.
- "Your photo" card on the Analyze page (tab renamed "Photo and video").
- Tests: tests/test_photo.py (4 fast with fake models, 1 slow with the real models on a SYNTHETIC frame). ruff clean, fast 417, slow 5, Vitest 20. Not checked on real photos here (none in the project).

## Client requirements, Step 18: documentation, evaluation, installer, transfer zip: 2026-12-22
- Docs: README (scene understanding, routines dormant), docs/client/USER_GUIDE.md (dashboard, Find my things, photo and video, spoken or written help), docs/client/LIMITATIONS.md (Dec 2026 limits), docs/REQUIREMENTS_TRACE.md (client requirements table), docs/ACTIVITY_DEFINITIONS.md (PROPOSED). Version 1.1.0.
- Evaluation: `scripts/evaluate.py --quick --no-live` (routine sections marked dormant, new section M): activity hybrid 0.917 (quick, 2 seeds), falls precision/recall 1.0 with 0/20 hard-negative alarms, body actions incl. reaching 0.994 (all SYNTHETIC); cooking flow in order on both seeds, frame accuracy 0.635/0.651. docs/EVALUATION.md results replaced; figures regenerated.
- Installer rebuilt with `scripts/build_installer.ps1 -SkipWheels` (no download); NOT install-verified (verify_installer.ps1 installs into %LOCALAPPDATA%\HBU, the running installed copy, which was left untouched). Transfer zip with scripts/make_transfer_zip.py. Not pushed to GitHub.
- Open for the owner: approve the PROPOSED definitions (Q5), real food-preparation clip (Q6), N2 buzzer rule, N5 reference picture; webcam speed with the `low` profile (needs the installed HBU stopped); why no phone/cup was detected on the webcam; YOLO-World install if keys/wallet are wanted; the paper draft was not updated.

## Follow-up 2026-12-22: objects outside the 80 COCO classes (a pen)
- Cause: a pen is not one of the 80 COCO classes, so the standard detector can never report it (phone = COCO "cell phone" can be, but the live scan's 320 px input makes a held-up phone small).
- Added: YOLOE prompt-free (`models/yoloe-11s-seg-pf.pt`, 27 MB, downloaded once from the ultralytics release; bundled by the installer and fetched by scripts/prefetch_models.py; no text model, works offline) as the default extra-object detector: 4,585 names incl. pen, pencil, phone, key, glasses, watch, remote, pan, pot, cutting board (no "wallet"). Live scan on by default every 4 s at 416 px behind the fall gate, body/clothing/room tags ignored, boxes merged with the COCO scan without doubles; also used by the photo analysis. `hbu/perception/open_vocab.py`.
- Speed (tea video, installed HBU running): fall lane 5.01 fps (min 4.4, 100 % >= 4) without and 5.00 fps (min 4.5, 100 %) with the extra scan (15 scans, about 330 ms each). Not yet checked with a real pen on the webcam (needs the installed HBU stopped).
- Tests: tests/test_open_vocab.py updated (on by default, merge, ignore list, slow real YOLOE offline). ruff clean, fast 419, slow 6, Vitest 20.
- Objects around the person (2026-12-22): `hbu/perception/around.py` lists the detected objects within `behaviour.around_distance` (1.5 person heights) of the main person, nearest first, as "in the hand" (wrist at the box; objects taller than 40 % of the body never), "on the ..." (relation) or "near"; live status `around`, the description "Around you: a phone in your hand, a cup on the table and a chair.", pills on the Live page, and per person in the photo analysis. Furniture, doors, windows and lamps no longer ignored by the extra detector; COCO scan threshold 0.35 -> 0.30. Tests: tests/test_around.py (3). Fast 422, slow 6, Vitest 20. Webcam check still pending (laptop on battery).
- Webcam check (2026-12-22, installed HBU stopped 153 s, mains): fall lane 5.2-5.4 fps, 100 % >= 4 with both scans (CPU 75 %); real objects found: chair, computer chair, cup, remote, phone ("iphone"), tv cabinet, first-aid kit, ring; no pen. But YOLOE prompt-free also named the person ("college student", "cousin"), clothing and hair, and rare things ("harpsichord", "vending machine"). Fixed: household allow list (`detector.open_vocab.live_allow`, 125 names), synonyms (iphone -> phone...), large boxes lying mostly on a person dropped (`off_person`); phone aliases iphone/smartphone. Tests updated; fast 423, slow 6, Vitest 20.
- Second webcam check (same conditions, 152 s): objects chair, curtain, first-aid kit, phone (35 of 45 samples); no person/clothing/rare labels; still no pen; fall lane 5.2-5.4 fps, 100 % >= 4. A partly visible chair was once "in the hand": furniture is now never held.

## Acceptance check against docs/CLIENT_REQUIREMENTS.pdf: 2026-12-23
- Every requirement checked; gaps found and closed: (3) bending / lying with only the upper body in view -> "unclear"; (4) live hand position, movement and held object from the pose key points (`HandWatcher`, Live page pills); (6) live picked up / put down on each fresh scan (only for objects still in view); (2, reference scenario) analysed videos also get the extra objects (cutting board, vegetables, pan) once per second of video; (10) scene sentence "The person is cutting vegetables and preparing food." when food preparation is recognised (cutting phrase no longer "cutting the knife"); (11) live prompts and observations go into the records.
- `scripts/acceptance_check.py` runs the tests per requirement and writes docs/ACCEPTANCE.md: 17 of 17 PASS (12 requirements, 4 app changes, the reference scenario); evidence mostly SYNTHETIC, stated per row. Not claimed: detection "as reliably as humans".
- Tests: tests/test_client_gaps.py (6). Fast 430, slow 6, Vitest 20; accelerated fall demo (SYNTHETIC): ALARM 63.4 s, 1 alert. One earlier test run stalled at start-up (1 s CPU) and was not reproduced.

## Real-world validation: 2026-12-23
- Guided webcam session and one real food-preparation video (Wikimedia Commons, CC BY-SA 4.0): docs/REAL_WORLD_VALIDATION.md. PASS: person detection and overlay, test alarm and I AM OK, no false alarm, fall monitor 4.5-5.4 fps (CPU 65-80 %). NOT TESTED: postures, hands raised, holding, pick up / put down (only head and shoulders were in view). FAIL: household objects in the room (shipped small models), real video: knife not detected, no cutting recognised, false labels.
- Defect fixed: "You are unclear." -> "I can't tell your posture: ... not visible.". Fast 430, slow 6. Installer not rebuilt (waiting for approval).

## Everyday object recognition, second real-world validation: 2026-12-23
- docs/OBJECT_RECOGNITION_VALIDATION.md, tool scripts/object_validation.py. Requirement NOT MET: shipped live scan recall 0.37 / precision 0.92 on 6 real room scenes (59 objects), a phone held close to the webcam found in 8 of 144 frames ("remote" 47 times), object labels flicker between frames (real video). Causes measured: small models and input sizes, a too-narrow household list for YOLOE names, close/cropped/back-side views, no temporal smoothing. Offline measurements of proposals: wider vocabulary recall 0.44 -> 0.54; 2-of-3 smoothing false labels 49 -> 34. No architecture changed; nothing applied.
- Applied after the owner's reference image: YOLOE names mapped and more allowed (live recall 0.37 -> 0.46), yolov8m at 0.25 for photo/video only (reference 7/10 object types, scenes recall 0.58, video analysis about 3x slower), stricter thresholds for scissors/toothbrush/remote (false scissors 79 -> 23), no crayon, table drawn, 20 labels, upper-body photo posture fixed. Tests: tests/test_detection_v2.py (5). Fast 435, slow 6, Vitest 20. Installer not rebuilt.
- Visible / possibly tiers live (2 of the last 3 scans) and in photos (confidence < 0.4); only visible objects are described, related, listed or spoken. Tests: tests/test_visible_possibly.py (4). Fast 439, slow 6, Vitest 20. Live scan at 640 px not applied (battery: speed not measurable).

## Live 640 px test: 2026-12-23
- docs/LIVE_640_TEST.md: offline accuracy 320/416 vs 640 px (scenes recall 0.46 -> 0.56, precision 0.90 -> 0.79; phone close-up 8 -> 0; false labels 49 -> 36; scan time 0.36 -> 0.72 s), SYNTHETIC fall logic correct at 2-6 fps. Webcam A/B pending (needs the installed HBU stopped, owner's permission). Tools: scripts/live_resolution_ab.py, configs/experiments/live_640.yaml. App configuration unchanged.
- Owner: books, chairs beside them not detected. Room frames: yolov8m whole-frame finds books 4/4 and bags 4/4 (yolov8n: books 1/4). Added a slow scene scan (yolov8m, every 10 s, fall gate), OFF until the webcam speed test (configs/experiments/scene_scan.yaml); head-worn labels (glasses on a face) dropped; strict thresholds for confused labels also in live scans. Tests: tests/test_scene_scan.py (3) + 1. Fast 443, slow 6.
- Webcam A/B (mains, installed HBU stopped 13 min): no setting keeps >= 4 fps in every sample; current 98 %/82 % (lowest 3.0/2.5), scene scan 69 %/93 % (lowest 0.0: a stall), 640 px 80 %/89 % (lowest 1.5). No object became visible in any run. Scene scan stays off, scans stay 320/416 px, defaults unchanged. docs/LIVE_640_TEST.md.
- START_HBU.cmd (scripts/start_hbu.ps1): checks all 7 model files and downloads missing ones once with scripts/prefetch_models.py (a GitHub copy has no weights); fails only without the pose model. Checked: -CheckOnly here (7 present) and a fresh clone (5 weights fetched).
