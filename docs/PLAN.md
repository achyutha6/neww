# Implementation Plan

Flagship scenario: **making tea**. It is the primary end-to-end demo, the task-guidance routine, the
synthetic-data generator and the separately reported evaluation set. Generic activities stay supported.

Source of truth: `Human_Behaviour_Understanding_Phase_Prompts.md` (flow), the abstract, and the
tea-making scenario change. See `docs/PROJECT_UNDERSTANDING.md` for how conflicts were resolved.

## Key design decisions

| Decision | Why |
|---|---|
| **Two perception modes behind one `PerceptionStage` interface**: `real` (YOLOv8n + ByteTrack + MediaPipe Hands) and `synthetic` (ground-truth boxes and landmarks from the tea-scene simulator). `auto` picks `synthetic` when a `<video>.gt.json` sidecar exists. | The full downstream pipeline (interaction → activity → VLM → assist) then runs on identical code with no real video and no model downloads, and results from simulated perception are always labelled as such. |
| **Object vocabulary file** `configs/object_vocabulary.yaml` maps detector labels to canonical scene objects (`bottle`/`vase` → `kettle`, `bowl` → `container`, `cup`/`wine glass` → `cup`, `dining table` → `table`). Proxy objects are flagged `vlm_confirm: true`, and the VLM's object list confirms or renames them. | COCO has no kettle or tea-bag class. The mapping is editable, not hard-coded. |
| **Open-vocabulary detector** (YOLO-World) behind `detector.open_vocab.enabled` (default `false`) with text classes `kettle, tea bag, spoon, cup, sugar bowl, …`. | Gives kettles and tea bags real names when weights are available. YOLOv8n stays the default. |
| **VLM backends**: `anthropic` (needs a key, model `claude-opus-5-5`), `local_hf` (SmolVLM, optional install), `mock` (offline, deterministic), wrapped in a `FallbackChain`. Default chain `[anthropic, mock]`; tests force `[mock]`. | Works offline. Real semantics come in whenever a key is present. |
| **Video encoding**: H.264 through `imageio-ffmpeg` (browser-playable), falling back to OpenCV `mp4v`. | No system ffmpeg here, and browsers need H.264. |

## Phases

### Phase 1: Setup, architecture, schemas
Deliverables: `pyproject.toml`, `requirements.txt` (pinned after install), `CLAUDE.md`, `configs/default.yaml` + `hbu/config.py` (typed, `HBU_*` env overrides), `hbu/schemas.py`, `utils/` (video I/O, logging, timing, device), `pipeline.py` with stage ABCs, `scripts/run_video.py`, the **tea-scene renderer + scenario generator** (`hbu/synthetic/`) and `scripts/make_synthetic_video.py` producing `data/samples/tea_{normal,skip_step,out_of_order}.mp4` + `.gt.json`, `docs/ARCHITECTURE.md`.
Acceptance: `pip install -e .` OK; `pytest` + `ruff check` clean; `run_video.py --source data/samples/tea_normal.mp4` writes `outputs/<run>/annotated.mp4` + `log.json`.

### Phase 2: Detection, tracking, hand pose
Deliverables: `perception/detector_tracker.py` (YOLOv8 + ByteTrack, optional YOLO-World, vocabulary mapping, stride/interpolation, mock), `TrackManager` (history, velocity, ghost persistence), `perception/hand_pose.py` (MediaPipe Tasks/legacy, pose labels open/fist/pinch/point, hand→person association, mock), `perception/synthetic.py`, basic overlay, FPS/latency printing, `--device/--imgsz`.
Acceptance: unit tests for track history/velocity/ghosting, pose geometry and association; a slow real-model test on the ultralytics sample image; synthetic tea video shows boxes, IDs and hand skeletons; FPS printed and recorded.

### Phase 3: Interaction analysis
Deliverables: `interaction/relations.py`, `hoi.py` (scored near/touching/holding/pointing_at/using; tea rules in `configs/interaction_rules.yaml`: kettle above cup = pouring cue, spoon in cup, cup near face), `motion.py` (speed, energy, stillness, path length, jerk, **periodicity for stirring**), `tracker.py` (hysteresis + EMA + start/end events), overlay lines, `scripts/debug_interactions.py` (timeline + CSV).
Acceptance: approach→grasp→release test yields exactly one start and one end; periodicity detector fires on a circular trajectory but not on a linear one; the tea video timeline shows kettle near→holding→released without flicker.

### Phase 4: Activity recognition
Deliverables: `configs/activities.yaml` (pouring, adding_ingredient, stirring, drinking, picking_up_object, placing_object, idle) with cues, evidence strings and phrases; `activity/features.py`, `rules.py`, `classifier.py` (RandomForest), `temporal.py` (fusion + min-duration smoothing + segments); `scripts/build_dataset.py` (synthetic tea sequences with randomised layouts and timings, plus `data/labeled/` clips if present), `scripts/train_classifier.py` (CV metrics + confusion matrix, labelled synthetic/real).
Acceptance: feature determinism, rule scoring, no-flicker smoothing and classifier round-trip tests; training writes the model + metrics; the tea demo log lists ActivityEvents with evidence.

### Phase 5: VLM + adaptive prompt generation
Deliverables: `vlm/backends.py` (Mock, LocalHF, Anthropic, FallbackChain), `keyframes.py` (event/low-confidence/periodic triggers, cooldown, sharpness), `prompt_builder.py` (relevant-entity selection, structured facts, templates in `configs/prompt_templates.yaml` incl. **tea `task_step_check`**, `safety_check`, `object_guidance`, `activity_verification`, `general_description`; token budget; static baseline), `vlm_engine.py` (async worker, JSON parsing, fusion, cache, proxy-object confirmation, `vlm_log.jsonl`), `scripts/compare_prompts.py`.
Acceptance: template-selection, relevance, budget, trigger, parsing, fallback tests pass with Mock; the tea demo logs prompts/responses without blocking; the comparison CSV is produced.

### Phase 6: Assistive feedback + tea task guidance
Deliverables: `configs/tasks/make_tea.yaml` (5 steps, sugar/milk optional) and two more routines; `assist/task_guidance.py` (state machine: advance, missed, out-of-order, optional; object guidance "The spoon is on your right"); `assist/feedback.py` (priority, cooldown, dedup, quiet mode, modalities, verbosity); `configs/safety_rules.yaml` (hot kettle/cup moved fast, knife); `assist/tts.py` (pyttsx3 → gTTS → silent, non-blocking, to file); `describer.py`; overlay caption bar + **live tea checklist** + target highlight; strings in `configs/strings/en.yaml`.
Acceptance: state-machine tests for normal / skipped / out-of-order; priority/cooldown/dedup tests; TTS chain with mocks; the tea demo video shows the checklist progressing, and the log shows no repeated messages.

### Phase 7: Web app, evaluation, documentation
Deliverables: FastAPI (`/analyze/video`, `/jobs/*`, `/health`, `/version`, `WS /stream`), Streamlit UI (Upload, Webcam snapshot, **Task Mode with Make Tea default and checklist beside the video**, Settings, Results); `scripts/evaluate.py` → `outputs/eval/` (activity accuracy/F1/confusion, ablation, efficiency, task-tracking on tea variants, feedback appropriateness; **tea results reported separately, marked synthetic**; auto-picks `data/labeled/make_tea/`); figures; `docs/EVALUATION.md`, `docs/RECORDING_GUIDE.md`, `docs/user_study_template.md`, `docs/PAPER_DRAFT.md`, README; CI workflow.
Acceptance: API test client + `/health` OK; Streamlit app boots headless and processes the tea video; `evaluate.py` regenerates all tables and figures; full test suite + ruff + coverage report.

### Phase 8: Deployment
Deliverables: `Dockerfile` (python:3.10-slim, CPU torch, libgl/ffmpeg/espeak), `.dockerignore`, `docker-compose.yml`, `deploy/start.sh` (Streamlit :7860 + FastAPI :8000), `deploy/huggingface/` (Space README front matter, `deploy.py` + `deploy.sh` using `HF_TOKEN`), `render.yaml`, Nginx example, `docs/DEPLOYMENT.md`, secret scan.
Acceptance: the container entry command runs natively (Docker not installed here); Space created and the app answers at its URL once the token is provided; the final smoke test is recorded in PROGRESS.md.
