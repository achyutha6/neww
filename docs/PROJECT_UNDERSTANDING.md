# Project Understanding: Human Behaviour Understanding for Intelligent Assistive Systems

Analysis date: 2026-12-06. Written before any project code exists.

## 1. Folder inventory

| Path | Size | What it is |
|---|---|---|
| `Human_Behaviour_Understanding_Phase_Prompts.md` | 35 KB | An 8-phase build plan: architecture diagram, technology choices, engineering rules, planned repo layout, and per-phase tasks with a Definition of Done |

The folder contains nothing else: no demo app, no diagram images, no sample videos, no images, no datasets, no labeled clips, no model weights, no code. It is also not a git repository.

The phase-prompt document is therefore the only **flow/design source**. There is no runnable **demo**. Its abstract and phase list match the abstract in the request.

## 2. Machine environment (checked, not assumed)

| Item | Status | Impact |
|---|---|---|
| Python | 3.12.10 (default), 3.11 also installed | Meets the 3.10+ requirement. Pin versions that install on 3.12. |
| GPU (`nvidia-smi`) | Not found | Everything runs on CPU. Device selection stays automatic (`cuda` if available, otherwise `cpu`). |
| git | Not installed | The CI workflow file can be written but not exercised here. The HF deployment will use `huggingface_hub` uploads, not `git push`. |
| Docker | Not installed | The Dockerfile cannot be built locally. Phase 8 validates it statically and runs the same entry command natively. The real build happens on Hugging Face Spaces. |
| ffmpeg | Not installed | Use OpenCV's writer. Browsers often refuse `mp4v` MP4, so the app needs a browser-playable fallback (H.264 through `imageio-ffmpeg` if it installs, otherwise WebM/VP8 or an animated preview). |

## 3. Intended flow (from the phase document)

```
Input: video file | webcam index | image folder
  │  utils/video_io.py: fps resampling, resize, frame_idx + timestamp
  ▼
[1] Perception: YOLOv8n detection + ByteTrack tracking (persistent track IDs)
               + TrackManager (history, velocity, speed, ghost persistence through occlusion)
               + MediaPipe Hands (21 landmarks, handedness, pose label: open/fist/pinch/point)
               + optional body pose; hands assigned to person boxes
               → FrameContext(persons, objects)
  ▼
[2] Interaction: spatial relations (IoU, normalized distance, relative position, containment)
               + per-(hand, object) HOI score (fingertip distance, overlap, hand pose, motion coupling)
               → near / touching / holding / pointing_at / using (object-specific rules in YAML)
               + motion features (speed, energy, stillness, path length, jerk, periodicity)
               + InteractionTracker with hysteresis/EMA → stable Interactions + start/end events
  ▼
[3] Activity:  sliding-window feature vector → rule engine (YAML activity vocabulary, evidence strings)
               + small scikit-learn classifier (trained on synthetic and, if present, real labeled clips)
               → fusion + minimum-duration smoothing → ActivityEvent segments
  ▼
[4] VLM layer: keyframe trigger (interaction change, activity change, low confidence, periodic, with cooldown)
               → sharpest 1–3 frames
               → ADAPTIVE PROMPT: relevant entities only, relations, motion, hypothesis,
                 event history, task step; template chosen by situation
                 (activity_verification / object_guidance / task_step_check / safety_check / general)
               → backend chain (Mock | local SmolVLM | Anthropic API), async and non-blocking
               → parsed SemanticResult fused with ActivityEvent (agree → boost, disagree → "hybrid")
               (static "describe this image" prompt kept as the ablation baseline)
  ▼
[5] Assist:    describer → SceneDescription
               + task routines (YAML state machine: next step, missed or out-of-order steps)
               + object guidance ("the cup is to your right")
               + feedback manager (priority safety > correction > guidance > descriptive, cooldown, dedup)
               → text caption, TTS audio (pyttsx3 → gTTS → silent), visual overlay (boxes, skeletons,
                 interaction lines, activity label, caption bar, task checklist)
  ▼
Outputs: annotated video, JSON log (events, descriptions, feedback timeline), vlm_log.jsonl,
         audio files, evaluation tables and figures
  ▼
[6] App:       FastAPI (upload → background job → result/video; /health, /version; WS /stream)
               + Streamlit UI (Upload, Webcam, Task Mode, Settings, Results); runs the pipeline in-process
  ▼
[7] Deploy:    Dockerfile → Hugging Face Space (plus documented Render/VPS alternatives)
```

How the "demo" is meant to behave (taken from the Definitions of Done): you upload or point at a short video of a person doing an everyday task (for example making tea or drinking from a cup). The system returns an annotated video with tracked boxes and IDs, hand skeletons, hand-to-object lines labelled near/holding, the current activity label, a caption bar and a task checklist. It also returns a JSON timeline of activities with evidence, VLM descriptions, and spoken or text guidance with no repeated messages.

## 4. What exists vs what is missing

**Exists:** the design and plan (architecture, schemas, module list, config keys, test expectations, evaluation design, deployment approach).

**Missing (all of it will be built):**
- The `hbu` package and every module, configs, scripts, tests, and the docs (`CLAUDE.md`, ARCHITECTURE, PROGRESS, EVALUATION, DEPLOYMENT, PAPER_DRAFT)
- **Sample videos.** A synthetic video will be generated. A real royalty-free clip will be downloaded only if the network allows.
- **Labeled real clips** (`data/labeled/<activity>/`). Without them, every accuracy number will be synthetic-only and labelled that way. Real-data accuracy cannot be reported until clips are supplied.
- **Model weights** (YOLOv8n, MediaPipe hand model, SmolVLM). These download at first use. Tests never need them, because mocks are used.
- **Credentials:** an HF token (needed only at deployment) and an optional `ANTHROPIC_API_KEY`.

## 5. Conflicts and decisions

There is no demo, so "follow the demo/flow" means following the phase document. The abstract's components all appear in that flow: detection/tracking, spatial + HOI, motion/temporal, VLM, adaptive prompts, and text/audio/visual feedback. The remaining conflicts are about process and environment:

| # | Conflict | Resolution |
|---|---|---|
| 1 | The phase document says to stop after each phase and wait for the next prompt. The current request says to run all phases without waiting. | Follow the current request: run phases 1→8 continuously, with tests, a demo run and a PROGRESS.md update after each. |
| 2 | The phase document's first action is to save rules to `CLAUDE.md` and stop. | Create `CLAUDE.md` as part of Phase 1 and do not stop. |
| 3 | HF Spaces supports "Docker SDK or Streamlit SDK". The request requires a Dockerfile, a Streamlit UI and FastAPI. | Use the **Docker SDK**. One container runs Streamlit on port 7860 (the public port) and FastAPI on an internal port, both managed by a small entrypoint script. |
| 4 | Phase 8 says to build and run the Docker image locally. Docker is not installed. | Validate the Dockerfile statically, run the identical entry command natively, and let the Space perform the real build. Record this honestly in PROGRESS.md. |
| 5 | Phase 7 asks for GitHub Actions CI. git is not installed. | Write `.github/workflows/ci.yml`. Run the same lint and test commands locally as the proof that it works. |
| 6 | Phase 2 mentions MediaPipe's legacy `mp.solutions` or the Tasks API. | Inspect the installed version. Prefer the Tasks `HandLandmarker` (its `.task` model downloads at first use), and fall back to legacy `solutions` if present. Behind an interface with a mock either way. |
| 7 | Evaluation asks for a real-data ablation, and no real labeled data exists. | Ship the full evaluation script. Report only synthetic results, clearly marked as synthetic. The script re-runs automatically on real clips once they exist. No invented numbers. |
| 8 | The user-study "assistive quality" metric needs human annotation. | Provide the questionnaire template and annotation format. Report feedback-appropriateness only on a scripted, hand-annotated synthetic timeline, labelled as such. |
| 9 | No ffmpeg; browsers may not play `mp4v` video. | Detect a browser-playable codec at runtime and fall back gracefully (see §2). |

## 6. Open questions (non-blocking; defaults in brackets)

1. Do you have real clips of the target activities to put in `data/labeled/<activity>/`? [Default: synthetic-only evaluation, clearly marked]
2. Should the deployed Space use the Anthropic API backend (needs an `ANTHROPIC_API_KEY` Space secret) or the free local/mock path? [Default: local SmolVLM if the free CPU tier's memory allows, otherwise Mock, with the API as an opt-in secret]
3. The HF Space name and whether it is public. [Asked at deployment time, together with the token]
