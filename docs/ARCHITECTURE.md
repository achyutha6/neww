# Architecture

One system on **one camera**: a **fall monitor** that is always on (fall state machine, alarm,
siren, voice, red screen) and a **task assistant** that guides **Make tea**, **Brush teeth** and
**Take medicine** step by step. Tea making is the flagship routine; all three are simulated and
evaluated. The same code serves any routine in `configs/tasks/*.yaml` and any activity in
`configs/activities.yaml`. **The fall alarm always has priority.**

## The combined live system (one camera, two lanes)

```mermaid
flowchart LR
    CAM[Webcam 0<br/>DirectShow] --> CAP[Capture thread<br/>newest frame only,<br/>reconnect, dark/blocked check]
    CAP --> FL
    subgraph FL[Fall lane: every frame it can take, real-time stamps]
      direction TB
      POSE[YOLOv8n-pose + track ids<br/>COCO-17 keypoints] --> FEAT[Pose features<br/>torso angle, drop speed,<br/>stillness, body heights/s]
      FEAT --> FSM[Fall state machine<br/>check-in 10 s, pre-alarm 30 s, alarm 60 s,<br/>possible-injury indicators halve the timers]
      POSE --> GEST[Both arms raised 2 s = I am OK]
      POSE --> BA[Body actions<br/>rules + RandomForest]
      GEST --> FSM
      FSM --> ALM[Alarm controller<br/>voice, banner, siren]
      FSM --> INC[Incidents<br/>one escalation, reminders, resolved]
      INC --> SINKS[JSONL alert log<br/>+ one snapshot per alarm]
    end
    FL -- "frame + pose (shared),<br/>latest-only slot" --> TL
    subgraph TL[Task lane: own thread, nominal 3 fps, paused during any fall check]
      direction TB
      DET[YOLOv8n + ByteTrack objects<br/>+ fall-lane pose attached by IoU] --> HANDS[MediaPipe hands]
      HANDS --> HOI[Hand-object interactions]
      HOI --> ACT[Activity: rules + classifier]
      ACT --> VLM[VLM check, adaptive prompts<br/>offline mock by default]
      VLM --> TSM[Task state machine<br/>make_tea / brush_teeth / take_medicine]
      TSM --> FB[Feedback manager<br/>priority, cooldown, no repeats]
    end
    FB -- "task voice only while no fall episode" --> SPK[Speakers]
    ALM --> SPK
    FL --> API[FastAPI 127.0.0.1:8000<br/>/live, /task, /setup, /alerts, MJPEG]
    TL --> API
    API --> UI[React client served by the API at 127.0.0.1:8000/app]
    WD[Launcher + watchdog] -. restarts .-> API
    WD -. restarts .-> UI
```

- **Only one component opens the camera** (`hbu/live/camera.py` capture thread). The task lane
  never touches it: it receives the frames the fall lane has processed, through a one-frame
  slot, so a slow task lane only drops task frames.
- **Fall priority.** The task lane pauses completely while a fall episode, the siren or a test
  alarm is active (`LiveMonitor.fall_quiet`), backs off when the fall lane drops below
  `tasks.min_fall_fps`, and its voice uses a separate speech queue whose audio is played only if
  no fall episode is active at that moment. A task message can therefore never delay, replace or
  mute a fall warning or siren.
- **Shared detections.** The pose model runs once (fall lane); the task lane attaches those
  keypoints to its own person tracks by box overlap (`SharedPosePerception`).
- **Real time, not frame counts.** The fall logic uses timestamps. The task pipeline was built
  for 15 fps video and counts frames, so the live lane runs at a nominal rate (`tasks.fps`,
  default 5, capped per routine by `tasks.routine_fps`) and every frame-count setting (activity
  windows, motion periodicity lags, tracker history, interaction hysteresis) is scaled to it
  (`hbu.live.task_lane.lane_config`). The lane reports when it runs slower than planned.
- Measured frame rates are in docs/EVALUATION.md (sections K and L).

### Task-lane settings and their trade-offs (`configs/safety.yaml`, `tasks:`)

| setting | default | lower cost by | what it costs (SYNTHETIC, EVALUATION.md L) |
|---|---|---|---|
| `routine_fps` | tea 5, brush 2, medicine 2 | a lower rate per routine | brush and medicine stay correct at 2 fps (6/6, 9/9); tea needs 5 (8/15 at 3 fps, 5/15 at 2) |
| `detect_interval_s` | 0 (every lane frame) | detecting objects less often (tracked in between) | tea 12/15 at 0.4 s and 8/15 at 0.8 s (stirring spoon lost); brush 5/6 at 0.8 s; medicine 9/9 |
| `hands_interval_s` | 0 (every lane frame) | reusing hand landmarks | tea 11/15 at 0.4 s (stirring rhythm lost) |
| `imgsz` | 416 | smaller detector input (320: about half the detector time) | not measurable in simulation; small objects (spoon, toothbrush) are found less often |
| `max_cpu_share` | 1.0 (off) | lane busy at most this share of the time | frames are dropped below the nominal rate: tea 1/15 at 2.5 of 5 fps (medicine and brush still correct) |
| `min_fall_fps` | 4 | the lane drops frames while the fall lane is slower | the same accuracy cost, accepted for safety |

Rule of thumb: lower the *nominal* rate (`routine_fps`), because the windows are scaled to it.
Do not let the lane drop frames below the rate it was configured for. The fall lane has no
task-related setting: it is never paused or throttled for a routine.

Measured on the development laptop (REAL models, CPU, the tea video looped, another HBU
monitoring the webcam in the background; `scripts/live_merge_benchmark.py`, December 2026):

| routine (task-lane rate) | fall lane fps | task lane fps / ms per frame |
|---|---|---|
| Make tea (5, detector 416) | 4.87 | 2.9 / 275 |
| Make tea (5, detector 320) | 7.7 | 4.05 / 202 |
| Take medicine (2, detector 416) | 7.7 | 1.85 / 231 |

The fall lane alone ran at 8.6 to 9.1 fps in the same runs.

## Behaviour layer (`hbu/live/behaviour.py`)

Always on next to the fall lane; advisory only.

- **Activity in context.** The fall lane's body action (standing, sitting, walking, lying down,
  bending, waving, falling) is combined with a low-rate object scan (YOLOv8n at 320 px every 3 s,
  own thread, newest frame only; about 33 ms per scan on the development laptop). A phone, a
  laptop / keyboard / mouse or a book within 0.25 body heights of a wrist (a phone: or the face)
  turns sitting / standing into `using_phone`, `working_at_computer` or `reading`. The scan pauses
  during any fall episode and while a routine runs (the task lane has its own detector).
- **Time patterns** in real time (`Episode`): continuous sitting (a 60 s break ends it), computer
  and phone use (2 min gaps tolerated), and stillness of a visible person (fastest keypoint below
  0.08 body heights / s, measured as the largest displacement over 2 s, so back-and-forth movement
  counts).
- **Smart prompts.** Wording uses the activity, the duration, the time of day and the repeat count
  ("it is getting late" after 21:00; the second reminder is phrased differently). One reminder at
  a time, repeated after 20 min, none in quiet hours (22:00 to 07:00), during a routine, or while a
  fall check, siren or test alarm is active. Prompts use the task voice (played only while no fall
  episode is active) and appear in the event log.
- **Prolonged inactivity.** Visible and not moving for 30 min: spoken "Are you OK?". Still no
  movement 2 min later: a note on the dashboard and in the event log. A person on the floor is
  the fall monitor's job, not this one's.
- **Records and behaviour change.** One JSON file per day (`outputs/records/activity_YYYY-MM-DD.json`):
  seconds per activity, active and monitored seconds per hour, prompts and notes. Labels and
  durations only, never images. They are written only while a live camera is monitored, never for
  sample videos, tests or the evaluation. From noon, today's active share of the monitored time is
  compared with up to 7 previous days that were monitored for a similar time (at least 3 days).
  Below half the usual share gives the note "less active than usual" (shown, not spoken).
- **API and UI.** `GET /behaviour/status`, `GET /behaviour/history?days=7`; a Behaviour card on the
  live screen (current stretches, today's totals, latest prompt, notes) and a History tab (stacked
  minutes per activity per day, with the same numbers in a table).

## Offline / task pipeline (data flow)

```mermaid
flowchart TD
    SRC[Video file / webcam / image folder] --> IO[utils.video_io<br/>resample to 15 fps, resize to 640 px]
    IO --> P
    subgraph P[1 Perception]
      direction LR
      D[YOLOv8n + ByteTrack<br/>or YOLO-World] --> V[Object vocabulary<br/>bottle to kettle]
      V --> TM[TrackManager<br/>history, velocity, ghosts]
      H[MediaPipe hands<br/>21 landmarks + pose label] --> AS[hand to person]
      SY[Synthetic perception<br/>simulator ground truth + noise]
    end
    P --> I
    subgraph I[2 Interaction]
      direction LR
      HOI[HOI scorer<br/>contact, grasp, pose, overlap, coupling] --> HY[Hysteresis tracker<br/>start / change / end events]
      MO[Motion<br/>speed, stillness, periodicity]
    end
    I --> A
    subgraph A[3 Activity]
      direction LR
      F[Window features] --> R[Rule engine<br/>activities.yaml]
      F --> C[RandomForest]
      R --> FU[Fusion + min-duration smoothing<br/>ActivityEvent segments]
      C --> FU
    end
    A --> L
    subgraph L[4 VLM layer, async]
      direction LR
      T[Trigger policy + keyframes] --> PB[Adaptive prompt builder<br/>relevant entities, facts, template]
      PB --> B[Backend chain<br/>Anthropic / SmolVLM / Mock]
      B --> PR[Parse + fuse + confirm proxy names]
    end
    L --> S
    subgraph S[5 Assist]
      direction LR
      TSM[Task state machine<br/>make_tea.yaml] --> FM[Feedback manager<br/>priority, cooldown, dedup]
      SF[Safety rules] --> FM
      DE[Describer] --> FM
      FM --> OUT[Text / TTS audio / overlay + checklist]
    end
    S --> APP[FastAPI + React client<br/>annotated.mp4, log.json, vlm_log.jsonl, audio]
```

## Stage contracts

Every stage implements `hbu.pipeline.Stage` (`start`, `process(ctx, frame)`, `finalize`,
`close`) and enriches one shared `FrameContext` (`hbu/schemas.py`).

| Stage | Reads | Writes | Implementations |
|---|---|---|---|
| Perception | frame | `persons` (with `hands`), `objects` (Tracks), `perception_source`, `ground_truth` (synthetic only) | `RealPerceptionStage`, `SyntheticPerceptionStage`, `AutoPerceptionStage` (chooses by sidecar) |
| Interaction | persons, hands, objects | `interactions` (stable), `interaction_events`, `motion` | `HOIInteractionStage` |
| Activity | interactions, motion, objects | `activity` (current segment), `activity_candidates` | `HybridActivityStage` (modes rules / classifier / hybrid) |
| Description | everything above + frame | `semantic`; may raise `activity.confidence` or mark disagreement; may set `Track.confirmed_label` | `VLMEngine` |
| Feedback | everything above | `task`, `feedback`, `caption` | `AssistFeedbackStage` |

Outputs of a run (`Pipeline.run`): `annotated.mp4` (H.264 through imageio-ffmpeg, else
mp4v), `log.json` (meta, timing, activity events, interaction events, VLM summary, feedback
timeline, task status with completions/issues, per-frame compact records),
`vlm_log.jsonl` (every prompt/response/latency/backend/trigger), `audio/*.wav|mp3`.

## Key design choices

- **Synthetic perception for an offline flagship demo.** `hbu.synthetic` simulates a
  tea-making session and outputs exactly what a perfect detector and hand tracker would
  report (raw COCO labels such as *bottle*, 21 hand landmarks). The synthetic stage adds
  configurable noise (box jitter, landmark jitter, dropped detections) and feeds the
  *same* downstream code as real video. Every result produced this way is labelled synthetic.
- **Proxy objects.** COCO has no kettle or tea bag. `configs/object_vocabulary.yaml` maps
  detector labels to canonical objects (`bottle`/`vase` → `kettle`, `bowl` → `container`);
  proxies are flagged `vlm_confirm`, shown as `kettle? (bottle)` until a real VLM names
  them, and `detector.open_vocab.enabled` switches to YOLO-World with text classes.
- **Hysteresis everywhere.** Interactions need `min_start_frames` to start and
  `min_end_frames` to end, activities need `min_segment_windows` to switch, task steps need
  `step_confirm_windows` of evidence, and feedback has cooldowns and de-duplication.
  Together these keep the output from flickering or repeating itself.
- **The VLM never blocks** (background thread). It is triggered by events, not frames.
  The offline mock can never raise confidence or confirm names, because it cannot see.
- **Interpretable first.** The rule engine provides human-readable evidence ("kettle held
  above the cup") that flows into prompts, overlays and logs.

## Adaptive prompt generation

`hbu/vlm/prompt_builder.py`:

1. **Entity selection.** Objects currently or recently (≤ `vlm.recent_s`) interacted
   with, a few objects close to them or to the hands, and the objects the current task
   step needs. Background detections are dropped.
2. **Facts with priorities.** Hands (relation and duration), objects (relative position,
   unconfirmed proxies), the hypothesis with its evidence, alternatives, motion, the task
   step ("making tea, step 3 of 5; done: …"), and recent events.
3. **Template choice.** `safety_check` (hot object moving fast, knife) → `task_step_check`
   (task active, tea-related activity; e.g. *"The user is making tea and is on step 3 (Add
   sugar or milk). Hand holds a spoon near the cup. Is the user adding sugar or milk or
   stirring?"*) → `object_guidance` (searching: hand moving, nothing held) →
   `activity_verification` (low confidence) → `general_description`.
4. **Output contract and budget.** JSON with `activity`, `objects`, `confidence`,
   `description`, `assistance_suggestion`, `step_answer`. Facts are dropped by priority
   until the approximate token count fits `vlm.token_budget`.
5. **Baseline.** `build_static()` gives "Describe this image." with the same output
   contract, for the ablation (`vlm.prompt_mode: static`).

## Tea task state machine

`hbu/assist/task_guidance.py` with `configs/tasks/make_tea.yaml`:

- Evidence types: `activities` (+ required objects), `transfer` (a held spoon touches a
  container and then enters the cup; each transfer completes one step), `relation`, and
  `alt` (serving = putting the cup down after stirring).
- When several steps match the same evidence (tea vs sugar), the routine order decides,
  unless the VLM answer or a VLM-confirmed container name contains a step keyword ("sugar").
- A later step completed while earlier required steps are pending marks them **missed**
  and records an **out_of_order** issue (or **missed** when the step is terminal). A missed
  step completed later becomes **done_late**. Optional steps become **skipped_optional**
  and are never reported.
- Guidance: start message, "Done: X. Next: Y. The spoon is on your left." (direction from
  the hand to the object, using the `assist.viewpoint` setting), search help after
  `search_timeout_s` without interaction, corrections, and a finish message.

## Take-medicine routine

`configs/tasks/take_medicine_reminder.yaml`: pour water (from a jug) -> take one pill -> drink
(terminal). It adds three generic routine features:

- **`object_overrides`** (applied by `hbu.perception.vocabulary.load_vocabulary` for the active
  routine): COCO has no pill bottle or jug, so while this routine runs a detected `bottle` is
  the `pill_bottle` and a `vase` is the `jug`. Only the mapping changes, so the feature vector
  and the trained classifier are the same for every routine. A water bottle on the same table
  would also read as the pill bottle (use a jug, the open-vocabulary detector, or a VLM).
- **`repeat_message`** on a step: when a finished step's activity is seen again in a new
  activity segment (starting at least `repeat_min_gap_s` after completion, so a flickering
  label is not a repeat), a **safety** alert is raised and a `repeated` issue recorded. This
  also runs after the routine has finished. Used for a second dose.
- **`finish_with_issues_message`**: the closing sentence after a missed step or a second dose,
  instead of "Medicine taken. Well done."

The pill step is the activity `taking_pill`: an empty hand at the person's face (feature
`hand_near_face`, no object held), usually in a pinch grip. The simulator
(`hbu/synthetic/medicine_scenario.py`) has the variants `normal`, `forgot_pill` and
`double_dose`.

## Brush-teeth routine

`configs/tasks/brush_teeth.yaml`: pick up the toothbrush -> brush -> put the toothbrush back
(terminal). `toothbrush` is a COCO class, so no proxy is needed. Brushing is the activity
`brushing_teeth` (toothbrush held at the face with a back-and-forth hand motion); the step
completes when the brushing segment ends. The simulator (`hbu/synthetic/brush_scenario.py`) has
the variants `normal` and `skip_brush` (picked up and put back without brushing: a skipped step,
closing sentence "Please brush your teeth before you finish."). The simulated brushing lasts a
few seconds; the two minutes in the step title are not timed.

## How to extend

- **New activity:** add an entry to `configs/activities.yaml` (cues over feature names
  from `hbu/activity/features.py`, evidence strings, phrase). Optionally add clips to
  `data/labeled/<activity>/`, then `python scripts/build_dataset.py && python
  scripts/train_classifier.py`. The classifier refuses to load if the feature set changed,
  and the pipeline falls back to rules until you retrain.
- **New object or proxy:** edit `configs/object_vocabulary.yaml`; add a "using" cue in
  `configs/interaction_rules.yaml` if needed.
- **New routine:** add `configs/tasks/<id>.yaml` and select it with
  `assist.active_task` or in the UI's Task Mode.
- **New VLM backend:** subclass `hbu.vlm.backends.VLMBackend` (`available`, `describe`)
  and register it in `build_backends`.
- **New language:** add `configs/strings/<lang>.yaml` with the same keys and set `assist.language`.
