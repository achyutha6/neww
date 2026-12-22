# Human Behaviour Understanding for Intelligent Assistive Systems

One camera, one CPU laptop, two jobs:

- **Fall monitor (always on).** If a person falls and does not get up, HBU asks "Are you OK?"
  (10 s), warns (30 s) and raises an **alarm** (60 s): a siren and a voice on the PC and a red
  screen; the alarm is logged with one snapshot. HBU does not contact anyone outside the room.
  Observed *possible injury indicators* (no movement, a
  hand held to the chest/head/hip, crawling, failed attempts to get up, no reaction) halve the
  timers; they are never presented as a diagnosis. Cancel with the **I am OK** button, the Space
  key, or by **raising both arms** for about 2 seconds.
- **Behaviour monitor (always on, advisory).** Recognises what the person is doing in context
  (sitting, standing, walking, lying down, using a phone, working at a computer, reading), tracks how
  long, and gives **smart reminders**: stand up after 45 min sitting, rest your eyes after 50 min at a
  computer, a break after 30 min on the phone, "Are you OK?" after 30 min without movement (then a note
  on the dashboard). Daily **activity records** (minutes per activity, labels only) feed a
  **History** tab and a "less active than usual" note. Never at night, never during a fall check.
- **Scene understanding (live, photos, videos).** Labelled boxes for every visible object (80 COCO
  classes, an exclude list, optional YOLO-World for keys, wallet, pan, pot, cutting board), the
  skeleton with posture (standing, sitting, walking, lying down, bending, waving, **reaching**;
  "unclear" when the legs are out of view), where things are (**on**, **next to**, **near**), a plain
  description ("You are sitting. I can see a cup. The cup is on the table."), **Find my things**
  ("Your keys are on the table, next to the wallet." or "I can't find your keys."), single
  **photo analysis**, and a **video summary** with the activity flow (for example cutting → mixing →
  stirring → cooking; PROPOSED definitions in [docs/ACTIVITY_DEFINITIONS.md](docs/ACTIVITY_DEFINITIONS.md)).
  Speed profiles `low | balanced | high`; help spoken, written or both (`assist.output`).
- **Task assistant (dormant in the app).** Step-by-step guidance through **Make tea**, **Brush
  teeth** and **Take medicine** stays in the code and tests (`tasks.routines_in_app` switches it back
  on); the continuous live analysis of hands and activities is off by default on a laptop like the test
  laptop (`tasks.analysis`), because it slowed the fall monitor below 4 frames/s.

**The fall alarm always has priority**: task feedback never delays, replaces or mutes a fall
warning or siren. Everything runs locally and needs no internet.

> HBU is an **assistive aid, not a medical device**. It can miss falls or raise false alarms,
> needs the whole body in view, and needs the consent of anyone filmed. All accuracy figures in
> this repository come from **SYNTHETIC** (simulated) data.

![Live dashboard (SYNTHETIC stub data)](docs/figures/ui_monitoring.png)

## How it works

```
                     ┌─► Fall lane: YOLOv8n-pose → pose features → fall state machine → alarm (voice,
Webcam ─► capture ───┤   siren, banner) → incidents → JSONL alert log + snapshot; body actions
(only one reader)    ├─► Behaviour layer: body action + object scan every 3 s (all objects; paused when the
                     │   fall lane slows) → boxes, relations, Find my things, description → activity in
                     │   context → sitting / screen / phone / inactivity time → smart prompts,
                     │   daily records (JSON, labels only) → History tab
                     └─► Analysis / task lane (optional, off by default; own thread, paused during any
                         fall check or when the fall lane slows): YOLOv8n + ByteTrack, shared
                         pose, MediaPipe hands → hand-object interactions → activities (rules + RandomForest)
                         → VLM check with adaptive prompts (offline mock by default) → task state machine
                         → feedback manager (priority, cooldown, no repeats) → voice / caption / checklist
FastAPI (127.0.0.1:8000) ─► serves the React client at /app/ (built from frontend/); launcher + watchdog
```

Details and the diagram: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The offline analysis of a
video (annotated video, activity timeline, interactions, VLM prompts, spoken feedback) uses the same
task pipeline.

## Install on a client PC (Windows 10/11, offline, no admin rights)

Double-click **`dist\HBU_Setup.exe`** (or unzip `dist\HBU_Portable.zip` and run
`Start HBU Monitor.bat`). It installs per user into `%LOCALAPPDATA%\HBU` with its own Python 3.12
and an offline wheelhouse, checks itself, and creates the **HBU Fall Monitor** Desktop shortcut.
Windows SmartScreen may say "Windows protected your PC": More info > Run anyway. See
[docs/client/QUICK_START.md](docs/client/QUICK_START.md).

The installer is built with `scripts\build_installer.ps1` (downloads the wheels once) and checked
with `scripts\verify_installer.ps1` (offline install, repair, fall demo with alarm log and
snapshot, watchdog, uninstall).

## Moving the project to another laptop

1. On this laptop, double-click **`MAKE_TRANSFER_ZIP.cmd`**. It writes `..\hbu-assistive-transfer.zip`
   (about 510 MB): the project with the Python 3.12 runtime and all packages for an offline first
   start. It never includes `.env`, this PC's settings (`configs\*.local.*`) or `outputs\` (alert
   log, snapshots, activity records).
2. Copy the zip to the other laptop (Windows 10/11, 64-bit), unzip it, open the `hbu-assistive`
   folder and double-click **`START_HBU.cmd`**.
3. The first start checks everything and installs only what is missing: Python 3.12 (bundled; if it
   is not there, installed with winget), the `.venv`, the packages (offline from the bundled
   wheelhouse; from the internet only if that is missing). Then it opens
   http://localhost:8000/app/ and the Setup tab. Later starts skip the installation.
   Keep the window open while HBU runs; close it to stop.

## Start, setup and the dashboard

- **Start**: the Desktop icon (installed) or, in this folder, `run_local.bat` (developer UI) /
  `run_live.bat` (live monitor in a console). The browser opens at http://localhost:8000/app/.
- **First start**: the **Setup** tab: 1 Camera (live preview, whole-body check) · 2 Sound · 3 Person
  and timers · 4 Check (frame rate, light, sound, sleep and
  camera-privacy settings; optional auto-start at login).
- **Live monitor tab**: camera with skeleton, body action and hand-object chip; a large status card
  (green MONITORING, blue CHECK-IN, amber POSSIBLE FALL / PRE-ALARM, red ALARM with a very large I AM OK
  button and countdown, grey NO CAMERA / PAUSED); the task checklist and Behaviour card; I am OK / Test alarm; the event
  log. **History tab**: minutes per activity per day, reminders and notes.
- **Routines tab**: start or stop a routine on the live camera, see guidance and issues, or run
  the routine on a bundled sample video. **Video analysis**: analyse your own video.
- **The interface** is a React app (`frontend/`, built with `npm run build` into `src/hbu/app/web`) that
  the local API serves; the client PC needs no Node.js and no internet.
- **Stop**: Start menu > HBU Fall Monitor > Stop HBU Monitor (installed) or `stop_local.bat`.

## The alarm

The alarm is local: siren (up to 5 minutes), spoken message and red screen on this PC. Someone must
be able to hear it, or the person needs another way to call for help. Each incident is written to
`outputs/alerts/alerts.jsonl` (alarm, "still down" every 10 minutes, resolved) with one annotated
snapshot in `outputs/alerts/snapshots`. Email alerts were removed on purpose (December 2026); the
old code is kept in `archive/merge_backup/email_removal/`.

## Demos (no camera needed, SYNTHETIC)

```powershell
# the 60 s fall alarm in about 6 s (clock x10; the banner says TEST RUN)
run_live.bat --source data\samples\falls\fall_no_recovery.json --time-scale 10 --port 8010
# a routine on a sample video (simulated perception from the .gt.json sidecar)
.venv\Scripts\python.exe scripts\run_video.py --source data\samples\tea_normal.mp4
.venv\Scripts\python.exe scripts\run_video.py --source data\samples\brush_normal.mp4
.venv\Scripts\python.exe scripts\run_video.py --source data\samples\medicine_double_dose.mp4
```

Samples (`data/samples/`): tea `normal`, `skip_step`, `out_of_order`, `rushed` (hot-kettle alert),
`no_sugar`; brush `normal`, `skip_brush`; medicine `normal`, `forgot_pill`, `double_dose`; and 12
fall / hard-negative skeleton scenarios with ground-truth times in `data/samples/falls/`.

## Developer setup and commands

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip uninstall -y opencv-python opencv-contrib-python   # keep only the headless OpenCV
.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps opencv-python-headless==5.1.0.95
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe scripts\prefetch_models.py          # YOLOv8n, YOLOv8n-pose, MediaPipe hands -> models\
```

| task | command |
|---|---|
| tests (offline) / real-model tests | `python -m pytest -q` / `python -m pytest -q -m slow` |
| lint | `python -m ruff check .` |
| all evaluation tables and figures | `python scripts/evaluate.py` (sections A-K, docs/EVALUATION.md) |
| synthetic videos / fall samples | `python scripts/make_synthetic_video.py` / `python scripts/make_fall_samples.py` |
| retrain classifiers | `python scripts/build_dataset.py; python scripts/train_classifier.py; python scripts/train_body_actions.py` |
| live frame-rate benchmark | `python scripts/live_merge_benchmark.py` |
| 5-minute camera stability test | `python scripts/stability_test.py` |
| dashboard screenshots | `python scripts/ui_screenshots.py` (headless Edge, offline) |

All settings: `configs/default.yaml` (+ `HBU_<SECTION>__<KEY>` environment overrides) and
`configs/safety.yaml` (fall timers and thresholds, alarm, alerts, live camera, task lane). User
settings from the wizard go to `configs/safety.local.yaml` and are kept on updates.

## API (127.0.0.1:8000, interactive docs at /docs)

| path | purpose |
|---|---|
| `GET /live/status`, `/live/stream` (MJPEG), `/live/page`; `POST /live/start`, `/live/stop`, `/live/cancel`, `/live/test-alarm` | fall monitor |
| `GET /task/routines`, `/task/status`; `POST /task/start?routine=make_tea`, `/task/stop` | task assistant on the live camera |
| `GET /behaviour/status`, `/behaviour/history?days=7` | behaviour layer and activity records |
| `GET /setup/cameras`, `/setup/preview`; `POST /setup/test-sound`, `/setup/system-check`, `/setup/reload` | setup wizard |
| `POST /analyze/video`, `/analyze/sample?scenario=tea\|medicine\|brush&variant=...`; `GET /jobs/{id}`, `/jobs/{id}/result`, `/jobs/{id}/video` | offline video analysis |
| `WS /stream?task=make_tea` | per-frame analysis of JPEG frames sent by a client |

## Results and limits

`python scripts/evaluate.py` regenerates every number in [docs/EVALUATION.md](docs/EVALUATION.md);
everything there is SYNTHETIC except the frame-rate measurements on this laptop. No real
recordings of the routines or of (safely staged) falls exist yet:
[docs/RECORDING_GUIDE.md](docs/RECORDING_GUIDE.md) and
[docs/FALL_RECORDING_GUIDE.md](docs/FALL_RECORDING_GUIDE.md) explain how to record them (never a
real fall). Known limits: [docs/client/LIMITATIONS.md](docs/client/LIMITATIONS.md).

## Privacy

Everything runs on the PC; no video is recorded (only one annotated snapshot at an alarm); the VLM
check is an offline mock unless deliberately changed; nothing is sent anywhere. See
[docs/client/PRIVACY_AND_CONSENT.md](docs/client/PRIVACY_AND_CONSENT.md).

## Licences

This code: MIT. **Ultralytics YOLOv8 and its weights are AGPL-3.0**: distributing HBU or offering it
over a network requires releasing the whole application's source under AGPL-3.0, or an Ultralytics
Enterprise licence for closed commercial use. MediaPipe: Apache-2.0. Full list:
[docs/client/LICENSES.md](docs/client/LICENSES.md) and `THIRD_PARTY_LICENSES.md` (generated at build time).
