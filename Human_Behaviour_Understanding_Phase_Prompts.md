# Human Behaviour Understanding for Intelligent Assistive Systems
## End-to-End Build Plan: Phase-Wise Prompts for Claude Code (VS Code)

---

## How to use this file

1. Create an empty folder (e.g. `hbu-assistive`) and open it in VS Code with Claude Code.
2. Paste the **Master Context Prompt** first. It tells Claude Code to save the project rules into `CLAUDE.md`, so every later phase remembers them.
3. Paste **Phase 1**, let it finish, run the "Verify" commands at the bottom of that phase, then paste **Phase 2**, and so on. Do not skip ahead; every phase builds on the previous one.
4. If a phase fails, paste the error back into Claude Code with: "Fix this, then re-run the Phase N acceptance checks."
5. Each phase ends with a "Definition of Done" checklist. Only move on when everything on it passes.

Overall architecture (what you are building):

```
Video / Webcam
   |
   v
[Perception]   YOLOv8 detection + ByteTrack tracking + MediaPipe hands/pose
   |
   v
[Interaction]  Spatial relations + hand-object interaction (HOI) + motion
   |
   v
[Activity]     Temporal window features -> rule engine + lightweight classifier
   |
   v
[VLM Layer]    Keyframe selection + Adaptive Prompt Generation -> Vision-Language Model
   |
   v
[Assist]       Activity description -> text / audio (TTS) / visual overlay + task guidance
   |
   v
[App + Deploy] FastAPI + Streamlit UI, Docker, Hugging Face Spaces
```

Technology choices (all free, CPU-friendly, with GPU used automatically if present):
Python 3.10+, PyTorch, Ultralytics YOLOv8 (detection + ByteTrack), MediaPipe (hands + pose), OpenCV, scikit-learn, a pluggable VLM backend (local SmolVLM/Qwen2-VL small model, Anthropic API, or a Mock backend for offline tests), pyttsx3/gTTS for audio, FastAPI, Streamlit, Docker, pytest.

---

# MASTER CONTEXT PROMPT (paste this first)

```text
You are the lead engineer building a complete, working, deployable project end to end. Do the work yourself in this repository; do not hand tasks back to me unless something truly requires my credentials or a decision.

PROJECT TITLE: Human Behaviour Understanding for Intelligent Assistive Systems

PROJECT ABSTRACT:
Intelligent assistive systems need to understand human activities and interactions with surrounding objects to give appropriate support. This project is a vision-based framework that combines human activity understanding with contextual human-object interaction (HOI) analysis. The system detects and tracks humans and objects in video, then analyzes spatial relationships, hand-object interactions, motion and temporal information to recognize activities. Vision-language models (VLMs) improve semantic understanding, and adaptive prompt generation creates scene-specific prompts using the relevant humans, objects and context. The resulting interaction information is converted into meaningful activity descriptions that drive context-aware assistance through visual, textual or audio feedback. Target applications: task assistance, object guidance, context-aware user support. Keywords: Context-Aware AI, Human Activity Understanding, Interaction Analysis, Computer Vision, Vision-Language Models, Intelligent Assistive Systems, Adaptive Prompt Generation.

ENGINEERING RULES (apply to every phase):
1. Language/tooling: Python 3.10+, package name `hbu`, src layout, type hints everywhere, dataclasses or pydantic for data schemas, `ruff` + `pytest`.
2. Everything must run on a CPU-only laptop (slower is fine) and use a GPU automatically if available.
3. Every external model/service sits behind an interface with a Mock/offline implementation so tests and demos run with no internet and no API keys.
4. All settings live in `configs/default.yaml` and are loaded by `hbu/config.py`. No magic numbers in code.
5. Every module gets unit tests in `tests/`. Use small synthetic data or generated frames; never require large downloads in tests.
6. Keep a running `docs/PROGRESS.md`: after each phase, record what was built, how to run it, known limitations.
7. Never invent results. Any metric reported anywhere must come from a script in this repo that I can re-run.
8. If a package version conflicts or an API has changed (e.g. MediaPipe Tasks API vs legacy solutions API), inspect the installed version and adapt; pin working versions in `requirements.txt`.
9. After finishing each phase, run the tests and the demo command for that phase, fix failures, and only then report.
10. Write clean, human-readable code and comments. No placeholder TODOs left in finished code.

PLANNED REPOSITORY LAYOUT (create as phases require):
hbu-assistive/
  CLAUDE.md                      (copy of these rules, so they persist)
  README.md
  requirements.txt / pyproject.toml
  configs/default.yaml
  data/samples/                  (small sample videos, git-ignored if large)
  docs/                          (PROGRESS.md, ARCHITECTURE.md, EVALUATION.md)
  src/hbu/
    config.py  schemas.py  pipeline.py
    perception/  (detector_tracker.py, hand_pose.py)
    interaction/ (relations.py, hoi.py, motion.py)
    activity/    (features.py, rules.py, classifier.py, temporal.py)
    vlm/         (backends.py, keyframes.py, prompt_builder.py, vlm_engine.py)
    assist/      (describer.py, feedback.py, tts.py, overlay.py, task_guidance.py)
    app/         (api.py, ui.py)
  scripts/       (run_video.py, evaluate.py, build_dataset.py, train_classifier.py)
  tests/
  Dockerfile  .dockerignore  deploy/

FIRST ACTION: Save these rules to CLAUDE.md in the repo root, create docs/PROGRESS.md, and reply only with "Context saved. Ready for Phase 1." Do not start any phase until I paste it.
```

---

# PHASE 1: Project Setup, Architecture and Data Schemas

```text
PHASE 1 of 8: Project foundation. Follow CLAUDE.md.

GOAL: A clean, installable repository with a shared data model, configuration, logging, a video I/O utility and a runnable skeleton pipeline using stub components, so every later phase plugs into a stable contract.

TASKS:
1. Create the repo layout from CLAUDE.md with a src-layout Python package `hbu`, `pyproject.toml`, `requirements.txt` (pin versions after installing and confirming they work: torch, torchvision, ultralytics, opencv-python, mediapipe, numpy, scikit-learn, pyyaml, pydantic, fastapi, uvicorn, streamlit, pyttsx3, gTTS, pillow, pytest, ruff, python-multipart), `.gitignore`, `README.md` skeleton.
2. Create a virtual environment, install requirements, and confirm imports work. If any package fails to install, find a working alternative and document it in docs/PROGRESS.md.
3. `configs/default.yaml` + `hbu/config.py`: typed config object covering: video (fps_target, resize, max_frames), detector (model name, confidence, iou, classes of interest), tracker (type, params), hands (max_hands, detection confidence), interaction (distance thresholds, IoU thresholds, hold-frames), activity (window_size, stride, smoothing), vlm (backend, model name, max_tokens, keyframe_count, trigger policy), assist (modalities on/off, language, tts engine, cooldown seconds), logging level.
4. `hbu/schemas.py`: define these data structures (dataclasses or pydantic):
   - BBox(x1,y1,x2,y2) with helpers: center, area, iou, distance_to, contains
   - Detection(label, conf, bbox, track_id|None)
   - Track(track_id, label, history of (frame_idx, bbox), velocity, speed)
   - HandState(hand_id, side, landmarks (21x3), bbox, handedness_conf, pose_label such as open/fist/pinch/point, fingertip_points)
   - PersonState(track_id, bbox, pose keypoints|None, hands list)
   - Interaction(person_id, hand_side|None, object_id, object_label, relation (near/touching/holding/pointing_at/using/none), confidence, since_frame)
   - FrameContext(frame_idx, timestamp, persons, objects, interactions, motion summary)
   - ActivityEvent(activity_label, confidence, start_frame, end_frame, participants, evidence)
   - SceneDescription(text, activity_events, prompt_used, source ("rule"|"vlm"|"hybrid"), latency_ms)
   - Feedback(text, audio_path|None, overlay_instructions, priority)
5. `hbu/utils/video_io.py`: robust generator-based reader for video file / webcam index / image folder, with fps resampling, resize, frame index + timestamp, and a VideoWriter helper.
6. `hbu/utils/logging.py` and `hbu/utils/timing.py` (simple stage timer that records per-stage latency, used later for evaluation).
7. `hbu/pipeline.py`: a `Pipeline` class that wires stages in order (perception -> interaction -> activity -> vlm -> assist) using abstract base classes (`PerceptionStage`, `InteractionStage`, `ActivityStage`, `DescriptionStage`, `FeedbackStage`). Provide trivial stub implementations so `python scripts/run_video.py --source <video>` runs end to end and writes an annotated output video plus a JSON log.
8. Generate a tiny synthetic test video programmatically (moving colored rectangles) into `data/samples/synthetic.mp4` via `scripts/make_synthetic_video.py`, and also download or create one short, royalty-free sample video if the network allows (otherwise skip and note it).
9. Write `docs/ARCHITECTURE.md` with the architecture diagram (ASCII or Mermaid), data flow, and the contract of each stage.
10. Tests: schema helper tests (IoU, distance, contains), config loading, video reader, pipeline smoke test with stubs.

DEFINITION OF DONE:
- `pip install -e .` works; `pytest` passes; `ruff check` is clean.
- `python scripts/run_video.py --source data/samples/synthetic.mp4` produces `outputs/annotated.mp4` and `outputs/log.json` with no errors.
- docs/ARCHITECTURE.md and docs/PROGRESS.md updated.

When finished, print the exact commands I should run to verify.
```

**Verify yourself:** `pytest -q` and `python scripts/run_video.py --source data/samples/synthetic.mp4`

---

# PHASE 2: Perception Layer (Detection, Tracking, Hand and Pose)

```text
PHASE 2 of 8: Perception. Follow CLAUDE.md. Phase 1 is complete.

GOAL: Replace the perception stubs with real detection, multi-object tracking, and hand/pose estimation, producing PersonState and object Track data per frame.

TASKS:
1. `hbu/perception/detector_tracker.py`: wrap Ultralytics YOLOv8 (default `yolov8n.pt`, configurable) with built-in ByteTrack tracking (`model.track(..., persist=True)`). Output Detection objects with stable track_ids. Config-driven class filter: person plus common assistive-scenario objects (cup, bottle, bowl, fork, knife, spoon, book, cell phone, laptop, keyboard, mouse, remote, scissors, toothbrush, chair, backpack, handbag, etc.; use COCO labels). Handle model download failure gracefully with a clear message and the option of a local weights path.
2. Maintain a `TrackManager` that stores per-track history (bbox center trajectory, last N frames), computes velocity and speed (pixels/frame, normalized by frame diagonal), handles track loss with a short "ghost" persistence (configurable frames) so brief occlusion by a hand does not delete an object.
3. `hbu/perception/hand_pose.py`: wrap MediaPipe Hands (check the installed version; use the Tasks API `HandLandmarker` if legacy `mp.solutions` is unavailable). Return HandState with 21 landmarks in pixel coordinates, handedness, hand bounding box, and a simple pose label (open, fist, pinch, point) computed from landmark geometry (finger extension via tip-to-wrist vs pip-to-wrist distances, thumb-index distance for pinch).
4. Associate hands with persons: assign each hand to the person bbox that contains the wrist (or nearest wrist-to-person-box overlap). Optionally add MediaPipe Pose (or YOLOv8-pose) behind a config flag for body keypoints and store in PersonState.pose.
5. Implement a `PerceptionStage` that, per frame, runs detection+tracking, hand landmarking, hand-to-person association, and returns a FrameContext with persons and objects populated. Include frame skipping/stride support so slow machines can run detection every N frames and interpolate in between.
6. `hbu/assist/overlay.py` (basic version): draw boxes with track IDs, hand skeletons, and labels onto frames. Make it reusable; later phases will add interaction and caption overlays.
7. Performance: record per-stage latency with the timer from Phase 1, print average FPS at the end of a run, and expose a `--device` and `--imgsz` option in `scripts/run_video.py`.
8. Tests: use a generated frame or a small image fixture; mock the YOLO model for logic tests (track history, velocity, ghost persistence, hand-person association, pose label geometry on hand-crafted landmark arrays). Add one real-model smoke test marked `@pytest.mark.slow`.

DEFINITION OF DONE:
- Running on a real sample video shows tracked persons/objects with stable IDs and hand skeletons in the annotated output.
- Average FPS and per-stage latency are printed.
- Fast tests pass; slow test passes when weights are available.
- docs/PROGRESS.md updated, including observed FPS on this machine.
```

---

# PHASE 3: Interaction Analysis (Spatial Relations, Hand-Object Interaction, Motion)

```text
PHASE 3 of 8: Human-object interaction analysis. Follow CLAUDE.md. Phases 1-2 are complete.

GOAL: Turn raw detections and hand landmarks into reliable, temporally stable interaction records (who is doing what with which object).

TASKS:
1. `hbu/interaction/relations.py`: spatial relations between person/hand and each object: IoU, normalized center distance, relative position (left/right/above/below/in front of), containment, and "object overlaps hand bbox" ratio. Pure functions with tests.
2. `hbu/interaction/hoi.py`: HOI scoring per (hand, object) pair per frame. Compute a score from: fingertip/palm-center distance to the object bbox (use minimum distance from any fingertip landmark to the bbox), hand bbox overlap with object bbox, hand pose label (fist/pinch suggests grasp, point suggests pointing_at), and object motion coupling (object velocity correlates with hand velocity => holding/carrying). Map to relation labels: near, touching, holding, pointing_at, using (holding plus an object-specific functional cue, such as cup near the face region, phone near the ear/face, knife with a food item nearby, keyboard/mouse with both hands near, toothbrush near mouth, book held open in front). Make object-specific "using" rules data-driven in `configs/interaction_rules.yaml` rather than hard-coded.
3. `hbu/interaction/motion.py`: per-person and per-object motion summaries over a sliding window: speed, direction, acceleration, motion energy, stillness duration, and hand trajectory features (path length, jerk, repetition/periodicity via autocorrelation, for actions like stirring, brushing, typing).
4. Temporal stabilization (important): implement an `InteractionTracker` that keeps per-pair state with hysteresis. A relation starts only after `min_start_frames` consecutive supporting frames and ends only after `min_end_frames` absent frames; confidence is an exponential moving average. Output stable Interaction objects with `since_frame`. Add "interaction events" (started/ended) so later stages can react to changes.
5. Update `FrameContext` to carry the stabilized interactions and a compact motion summary. Update the overlay to draw lines between hand and interacting object with the relation label.
6. Add `scripts/debug_interactions.py` that runs a video and prints a timeline of interaction start/end events, and saves a CSV (frame, person, hand, object, relation, confidence).
7. Tests: hand-crafted landmark/bbox scenarios (hand approaching then grasping an object, then releasing), asserting the hysteresis produces exactly one start and one end event; test the periodicity detector on a synthetic sine trajectory; test rule loading from YAML.

DEFINITION OF DONE:
- On a real sample video with a person picking up an object, the timeline shows a sensible near -> holding -> released sequence without flickering.
- Overlay displays interaction lines and labels.
- All tests pass. docs/PROGRESS.md updated with limitations (e.g. depth ambiguity, occlusion).
```

---

# PHASE 4: Temporal Activity Recognition

```text
PHASE 4 of 8: Activity recognition from interactions, motion and time. Follow CLAUDE.md. Phases 1-3 are complete.

GOAL: Recognize activities over time using a hybrid of (a) an interpretable rule engine and (b) a lightweight trained classifier, producing ActivityEvent segments.

TASKS:
1. Define the activity vocabulary in `configs/activities.yaml`, around everyday assistive scenarios, for example: drinking, eating, pouring, cooking/stirring, cutting, using_phone, using_laptop/typing, reading, writing, brushing_teeth, picking_up_object, placing_object, carrying_object, searching_for_object, idle/standing, walking, sitting, pointing_at_object. Each entry has: description, required interaction relations, required object classes, motion cues, min duration, and a user-friendly phrase template.
2. `hbu/activity/features.py`: build a fixed-length feature vector per sliding window (window_size and stride from config): counts and durations of each relation type, object-class one-hot weighted by interaction confidence, hand pose label histogram, motion statistics (mean/max speed, energy, periodicity), person posture cues (standing/sitting from bbox aspect ratio or pose), and stillness ratio.
3. `hbu/activity/rules.py`: rule engine that scores each activity per window from the YAML definitions and returns ranked candidates with human-readable evidence strings (e.g. "holding cup for 1.8 s, cup near face").
4. `hbu/activity/classifier.py`: a scikit-learn classifier (RandomForest or gradient boosting; keep it small and fast) trained on window features. Provide `scripts/build_dataset.py` to generate a labeled feature dataset from (a) videos placed in `data/labeled/<activity>/*.mp4`, and (b) a synthetic data generator that simulates interaction/motion sequences per activity so the classifier can be trained and tested without a large dataset. Provide `scripts/train_classifier.py` that trains, cross-validates, saves the model to `models/activity_clf.joblib`, and writes a confusion matrix image plus metrics JSON to `outputs/`. Be explicit in the logs about when metrics come from synthetic vs real data.
5. `hbu/activity/temporal.py`: fuse rules + classifier (weighted, configurable), apply temporal smoothing (majority vote or HMM-style minimum-duration smoothing), merge consecutive windows into ActivityEvent segments with start/end frames, participants and evidence. Handle "unknown/idle" gracefully with a confidence threshold.
6. Wire into the pipeline as the `ActivityStage`; add the current activity label to the overlay and to the JSON log.
7. Add a documented way to add new activities: edit `configs/activities.yaml` (and optionally add labeled clips). Describe it in docs/ARCHITECTURE.md.
8. Tests: feature-vector shape/determinism, rule scoring on hand-built windows, smoothing/merging behavior (no one-frame flicker segments), classifier train/predict round trip on synthetic data.

DEFINITION OF DONE:
- `python scripts/train_classifier.py` runs and saves the model and metrics.
- `python scripts/run_video.py --source <video>` outputs a video with activity labels and a JSON list of ActivityEvents with evidence.
- Tests pass. docs/PROGRESS.md states clearly which results are synthetic and which are real.
```

---

# PHASE 5: Vision-Language Model Integration and Adaptive Prompt Generation

```text
PHASE 5 of 8: VLM semantic layer and adaptive prompt generation. Follow CLAUDE.md. Phases 1-4 are complete.

GOAL: Use a vision-language model to improve semantic understanding, with prompts automatically built from the detected humans, objects, interactions, motion and context for each scene. This is the core novelty of the project, so make it rigorous and measurable.

TASKS:
1. `hbu/vlm/backends.py`: define `VLMBackend` (abstract: `describe(images: list[np.ndarray], prompt: str, max_tokens: int) -> str`) with these implementations selected by config:
   - `MockBackend`: deterministic offline output that echoes structured facts from the prompt (used in tests and offline demos).
   - `LocalHFBackend`: a small open model through Hugging Face transformers (default SmolVLM-256M/500M-Instruct; Qwen2-VL-2B as an optional config), loaded lazily, CPU-friendly, with clear error messages if weights cannot be downloaded.
   - `AnthropicBackend`: uses the Anthropic Python SDK with the image sent as base64; reads `ANTHROPIC_API_KEY` from the environment; model name from config; handles errors/timeouts and falls back to the next backend.
   - A `FallbackChain` that tries backends in the configured order.
2. `hbu/vlm/keyframes.py`: keyframe selection. Do not run the VLM on every frame. Trigger it when (a) an interaction starts or ends, (b) the recognized activity changes, (c) confidence is low or the activity is "unknown", or (d) a periodic refresh interval elapses. Select 1-3 representative frames per trigger (sharpness via Laplacian variance plus content change). Respect a cooldown so the VLM is not called too often; expose these knobs in config.
3. `hbu/vlm/prompt_builder.py`: ADAPTIVE PROMPT GENERATION. Build a scene-specific prompt from FrameContext/ActivityEvents:
   - Select only relevant entities: the person(s) involved, objects currently interacting or recently interacting, nearby salient objects; drop irrelevant background detections.
   - Include structured context: relations ("right hand holding cup, 0.8 s"), motion summary ("hand moving upward, slow"), the rule/classifier activity hypothesis with confidence, recent event history (last few events), and the assistive task mode if one is active (e.g. "user is following a tea-making routine, step 3").
   - Choose a prompt template based on the situation (e.g. activity_verification when confidence is low; object_guidance when the user appears to be searching; task_step_check when a task routine is active; safety_check for knives/hot items; general_description otherwise). Templates live in `configs/prompt_templates.yaml` with placeholders.
   - Constrain the output format (short plain sentences, optional JSON with fields: activity, objects, confidence, assistance_suggestion) and add a token-budget guard so prompts stay short.
   - Provide a `static baseline prompt` (generic "describe this image") for ablation.
4. `hbu/vlm/vlm_engine.py`: orchestrates keyframes -> prompt -> backend -> parse response (robust JSON parsing with plain-text fallback) -> a `SemanticResult`. Fuse with the recognized ActivityEvent: if the VLM agrees, boost confidence; if it disagrees, keep both and mark source as "hybrid" with the disagreement noted. Cache results for near-identical contexts to save calls. Run VLM calls asynchronously (thread or queue) so the video pipeline never blocks; display the latest available result.
5. Log every prompt, response, latency and backend used to `outputs/vlm_log.jsonl` for later analysis and the paper.
6. Tests: prompt builder produces the right template and includes only relevant entities for crafted contexts; token budget respected; keyframe trigger logic; JSON parsing robustness (malformed output); fallback chain behavior with a failing backend; everything runs with MockBackend.
7. Add `scripts/compare_prompts.py` that runs the adaptive prompt versus the static baseline prompt on the same keyframes and saves a side-by-side table (prompt length, latency, response, and, when ground-truth labels exist, keyword match to the label) as CSV.

DEFINITION OF DONE:
- With MockBackend, the full pipeline runs offline and logs prompts/responses.
- With a real backend (local or API key set), the pipeline produces VLM descriptions on keyframes without blocking video processing.
- `scripts/compare_prompts.py` produces the comparison CSV.
- Tests pass. docs/PROGRESS.md updated with latency numbers and known failure modes.
```

---

# PHASE 6: Assistive Feedback (Text, Audio, Visual) and Task Guidance

```text
PHASE 6 of 8: Context-aware assistance. Follow CLAUDE.md. Phases 1-5 are complete.

GOAL: Convert activity and interaction understanding into helpful, non-annoying feedback delivered as text, speech and visual overlays, plus step-by-step task assistance.

TASKS:
1. `hbu/assist/describer.py`: build natural-language activity descriptions from ActivityEvents plus interactions plus the VLM result. Templates from `configs/activities.yaml` for the rule-based path; use the VLM sentence when available and confident. Produce a `SceneDescription` in simple, clear language suitable for assistive use (short sentences, active voice, object names the user would say).
2. `hbu/assist/task_guidance.py`: define task routines in `configs/tasks/*.yaml` (e.g. `make_tea.yaml`, `brush_teeth.yaml`, `take_medicine_reminder.yaml`) as ordered steps, each with the expected interaction/activity/object evidence and a user prompt. Implement a task state machine that advances when evidence is observed, detects missed or out-of-order steps, and generates guidance ("Next: pour hot water into the cup. I can see the kettle on your left."). Include object guidance: when the user seems to be searching (head/hand scanning without interaction), tell them where the target object is relative to their hand/body using the last known location from tracking ("The cup is on the table, to your right.").
3. `hbu/assist/feedback.py`: a feedback manager that decides WHAT to say and WHEN: priority levels (safety > task correction > guidance > descriptive), cooldowns, de-duplication (do not repeat the same message), a quiet mode, and per-modality toggles from config. Safety rules in a YAML file (e.g. knife held with no person-facing cue, hot cup alert, leaving an item behind when walking away).
4. `hbu/assist/tts.py`: text-to-speech with an engine chain: pyttsx3 (offline) -> gTTS (online) -> silent fallback; run non-blocking; also support writing the audio to a file so the web app can play it in the browser.
5. Extend `hbu/assist/overlay.py` with a caption bar, the current task checklist (done / current / upcoming), and highlighted target objects for guidance.
6. Pipeline integration: the FeedbackStage emits Feedback objects (text, audio path, overlay instructions). Save a timeline of all feedback to the JSON log.
7. Add a "persona/accessibility" config: verbosity levels (brief, normal, detailed) and language (English default; structure strings so more languages can be added).
8. Tests: feedback priority and cooldown logic, de-duplication, task state machine (correct order, skipped step, out-of-order step), object-guidance direction phrasing, TTS fallback chain with mocks.

DEFINITION OF DONE:
- A demo video with a task routine shows live checklist progress, spoken (or silent-fallback) guidance and caption overlays.
- Feedback does not spam: demonstrate cooldown behavior in the log.
- Tests pass. docs/PROGRESS.md updated.
```

---

# PHASE 7: Application (API and UI), Evaluation, Testing and Documentation

```text
PHASE 7 of 8: Product layer and evaluation. Follow CLAUDE.md. Phases 1-6 are complete.

GOAL: A usable web application, reproducible evaluation with real numbers, a full test run, and complete documentation including a paper-ready results section.

PART A: APPLICATION
1. `hbu/app/api.py` (FastAPI): endpoints `POST /analyze/video` (upload a video, process it in a background task, return a job id), `GET /jobs/{id}` (status, progress), `GET /jobs/{id}/result` (JSON events/descriptions/feedback timeline), `GET /jobs/{id}/video` (annotated video), `GET /health`, and `WS /stream` for webcam frames in and live results out (JPEG frames over WebSocket, results as JSON). Add request size limits, file type validation, temp-file cleanup and CORS config.
2. `hbu/app/ui.py` (Streamlit): tabs for (a) Upload Video, (b) Live Webcam (streamlit-webrtc or a snapshot loop; use whichever works reliably, with the upload path as the guaranteed baseline), (c) Task Mode (choose a routine and get guidance), (d) Settings (backend choice, modalities, verbosity, thresholds), (e) Results (activity timeline chart, interaction table, VLM prompt/response viewer, feedback log, downloads). The UI should call the pipeline in-process by default, so one Streamlit app is deployable on its own, with an option to point at the FastAPI service.
3. Make the app robust on CPU-only hosts: low default resolution, frame stride, model size nano, and a visible progress bar.

PART B: EVALUATION (all numbers must come from re-runnable scripts)
4. `scripts/evaluate.py` with these experiments and outputs saved to `outputs/eval/`:
   - Interaction/activity accuracy: accuracy, macro-F1, per-class precision/recall, confusion matrix, on a labeled clip set (`data/labeled/`). If real labeled clips are few, say so in the report and also report on the synthetic set separately, clearly labeled.
   - Ablation: (1) rules only, (2) classifier only, (3) hybrid, (4) hybrid + VLM with static prompt, (5) hybrid + VLM with adaptive prompts. Report accuracy/F1 and VLM call count for each.
   - Efficiency: average FPS, per-stage latency, VLM calls per minute, with and without keyframe triggering.
   - Assistive quality: feedback precision/appropriateness on a small hand-annotated timeline, plus a simple user-study questionnaire template in `docs/user_study_template.md` (clarity, usefulness, annoyance, 1-5 Likert).
5. Produce figures (matplotlib) for the confusion matrix, ablation bar chart, latency breakdown and an activity timeline; save as PNG for the paper.
6. Honest limitations: write `docs/EVALUATION.md` that records dataset sizes, how labels were produced, what is synthetic, failure cases (occlusion, small objects, lighting, VLM hallucinations) with example frames saved to `outputs/eval/failures/`.

PART C: QUALITY AND DOCS
7. Run the entire test suite, `ruff`, and a coverage report; fix issues. Add GitHub Actions CI (`.github/workflows/ci.yml`) running lint + fast tests.
8. Write a complete `README.md`: overview, architecture diagram, install, quick start, configuration, how to add activities/tasks/backends, API reference, screenshots/GIF of the demo (generate from a real run), troubleshooting, limitations, license.
9. Write `docs/PAPER_DRAFT.md`: a structured draft (Introduction, Related Work placeholders to be verified by me, Method per module, Experiments using ONLY the numbers produced by evaluate.py, Discussion, Limitations, Conclusion). Use natural, plain academic prose; do not invent citations. Mark every reference needing my verification.

DEFINITION OF DONE:
- `streamlit run src/hbu/app/ui.py` works end to end with an uploaded video; the FastAPI service runs and `/health` responds.
- `python scripts/evaluate.py` regenerates all tables and figures.
- Full test suite and CI config are in place. README and docs are complete.
```

---

# PHASE 8: Deployment

```text
PHASE 8 of 8: Deployment. Follow CLAUDE.md. Phases 1-7 are complete.

GOAL: Package the project and deploy it so I get a public URL. Do everything that can be done without my credentials, and ask me only for what is strictly needed (tokens/account names).

TASKS:
1. Containerize: write a production `Dockerfile` (python:3.10-slim base, system packages needed for OpenCV/MediaPipe such as libgl1 and libglib2.0-0, ffmpeg, espeak for pyttsx3 fallback, CPU-only PyTorch wheels to keep the image small), a `.dockerignore`, and `docker-compose.yml` that runs the Streamlit UI and, optionally, the FastAPI service. Pre-download YOLO and the default VLM weights at build time or on first start with caching, and handle failures gracefully.
2. Build and run the image locally (if Docker is available), hit the health endpoint, and process the sample video inside the container. If Docker is not available on this machine, say so and still produce all files and validate them as far as possible (e.g. `docker build` dry checks, hadolint-style review, local run of the same entry command).
3. Primary deployment target: Hugging Face Spaces (Docker SDK or Streamlit SDK, whichever works with the dependencies). Create the `deploy/huggingface/` folder with the required `README.md` front matter (sdk, app_port, etc.), the entry command, and a `deploy.sh` script that creates the Space and pushes the code using `huggingface_hub` and my `HF_TOKEN` environment variable. Configure secrets (for example `ANTHROPIC_API_KEY`) via Space settings and document it. Default the deployed config to the CPU-friendly backend and the nano detector.
4. Alternative target documented and scripted: Render or Railway (a `render.yaml` or equivalent) and a plain VPS option with `docker compose up -d` plus an Nginx reverse proxy example. Note the resource limits (RAM/CPU) and how the config adapts (smaller model, lower resolution, frame stride) when resources are limited.
5. Add production hardening: environment-based config override (`HBU_*` variables), request size/time limits, structured logging, a `/health` and `/version` endpoint, cleanup of temp files, and no secrets in the image or repo (scan the repo for accidental keys).
6. Add `docs/DEPLOYMENT.md` with step-by-step instructions: required accounts and tokens, exact commands, expected URL pattern, how to update the deployment, how to roll back, and a troubleshooting table (out-of-memory, slow startup, webcam permission on HTTPS, model download failures).
7. Run a final end-to-end smoke test against the deployed or locally containerized app: upload a sample video, confirm annotated output, activity timeline, descriptions and feedback are returned. Save the result in `docs/PROGRESS.md`.
8. Final report: list everything delivered, the deployment URL (or the single command I must run with my token to obtain it), known limitations, and suggested next steps. Ask me for credentials only at the moment they are needed.

DEFINITION OF DONE:
- A container image builds and runs; health check passes.
- The Hugging Face Space deployment script is ready and, if I provide `HF_TOKEN`, deploys successfully and returns a public URL.
- docs/DEPLOYMENT.md is complete; final smoke test recorded.
```

---

## Notes and honest expectations

- **Deployment needs your credentials.** Claude Code cannot publish to Hugging Face, Render or Railway without your account token. Phase 8 prepares everything and asks for the token only at the last step. Create a free Hugging Face account and a write-access token ahead of time.
- **Free CPU hosting is slow.** Expect a few frames per second on the free Spaces tier. The Phase 8 config uses the nano detector, low resolution and frame stride to cope. Live webcam works best locally; the hosted demo is best for uploaded short videos.
- **VLM choice.** The small local model runs offline but is weaker. For the strongest demo and results, set `ANTHROPIC_API_KEY` and use the API backend; the Mock backend keeps tests free and offline.
- **Evaluation data.** The project is only as credible as its labeled clips. Record or collect 5 to 10 short clips per activity (even from your phone) and place them in `data/labeled/<activity>/`. Phase 7 reports synthetic and real results separately so nothing is overstated.
- **If a phase runs out of context,** start a new Claude Code session, ask it to read `CLAUDE.md` and `docs/PROGRESS.md`, then continue from the next phase.
