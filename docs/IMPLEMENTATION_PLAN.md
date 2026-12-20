# Implementation plan: client requirements of 17 December 2026

Source: *Client Requirements Summary – Human Behaviour Understanding* (`docs/CLIENT_REQUIREMENTS.pdf`; 12 requirements, 4
application changes, reference scenario), plus the owner's decisions and additions A and B
(2026-12-20). Written after a scan of the whole project. **No feature code has been changed for
this plan**; only Step 0 (branch and baseline) has been carried out.

**Rules for the work:** change only what the requirements ask for, one step at a time, run the
tests after each step, and say "unclear" instead of guessing.

---

## 0. Decisions (owner, 2026-12-20)

| # | Decision |
|---|---|
| Q1 | People are **tracked with IDs** (#1, #2, ...). No face recognition. |
| Q2 | The buzzer **starts as soon as a fall is detected** and **stays on until dismissed**. |
| Q3 | Routines are **removed from the app and the pipeline entry points**; the routine code and its tests stay in the project, **dormant**. |
| Q4 | The **idle status panel shrinks**; the large **"I AM OK"** button stays during check-in, warning and alarm. |
| Q5 | Definitions of cutting, mixing and cooking are **proposed to the owner and approved before Step 15** is built. |
| Q6 | Reference video and real clips: **pending with the client**. |
| Q7 | Replaced by addition A. |
| Q8 | **Behaviour reminders stay**; spoken or text is **a setting**. |
| Q9 | Records are kept **30 days**, with **CSV export**. |
| Q10 | Target hardware is **the current laptop** (Intel Core i5-8350U, 4 cores / 8 threads, 16 GB, no GPU, built-in webcam); speed profiles stay configurable. |
| Q11 | A **single photo** is enough for image analysis. |
| Q12 | The **full analysis runs in live mode**, with configurable frame skipping. |
| N1 | **YOLO-World stays optional**; detecting keys and wallet is **best-effort** with it. |
| N2 | The buzzer **stops by itself only if the fall monitor ends the episode because the person recovered** (stood up steadily before the check-in). Once the **check-in or alarm stage** is reached, **only "I AM OK"** stops it. *(To be confirmed with the client.)* |
| N3 | A **"Where are my keys?" button** plus an **automatic announcement when searching is recognised**; **no speech recognition**. |
| N4 | Searchable objects to start: **keys, wallet, phone**. |
| N5 | The owner reports `docs/reference_overlay.png` as added, but on 2026-12-20 **no such file was found** in the project folder or on the Desktop: **unclear**, please check the location. |

**Additions**

- **A. Every visible object.** Detect and draw labelled boxes for every visible object (for
  example a phone held up to the camera), using **all 80 COCO classes** with a configurable
  **exclude list**; object detection runs **continuously in live mode**; YOLO-World stays
  **optional** for non-COCO objects. The reference picture `docs/reference_overlay.png` was
  **not found** on 2026-12-20 (N5: unclear; until it is there, the target is "skeleton plus a
  labelled box on every visible object").
- **B. Finding objects.** Scenario: a person searches for their keys. The system detects the
  person, keys, wallet, table and other objects, recognises "searching and locating an object",
  and says aloud: "Your keys are on the table, next to the wallet." It never announces a location
  the detection does not support, and says "I can't find it" when unsure.

---

## 1. Status of each requirement

Legend: **Done** = works today as required · **Partly** = exists, but not in the form asked ·
**Missing** = not in the project.

### 1.1 The 12 requirements

| # | Requirement | Status | What exists today | Gap (after the decisions) | Files affected |
|---|---|---|---|---|---|
| 1 | Detect and identify people in live camera feeds, images and videos | **Partly** | People detected and tracked with IDs in the live camera (YOLOv8n-pose) and in videos (YOLOv8n + ByteTrack). Image folders from the command line only. | IDs are the agreed identification (Q1): done. Missing: single-photo analysis in the app (Q11). | `src/hbu/app/api.py`, `configs/default.yaml` (`app.allowed_extensions`), `frontend/src/components/Analyze.tsx`, `src/hbu/utils/video_io.py` |
| 2 | Detect surrounding objects reliably | **Partly** | YOLOv8n (COCO) with a fixed 21-class list; live: phone/laptop/book every 3 s; other objects only during a routine; YOLO-World in the code but off. | Addition A: all 80 COCO classes with an exclude list, continuous in live mode, boxes drawn; larger model per speed profile. Keys, wallet, cutting board, pan, pot are **not COCO classes** (YOLO-World needed). | `configs/default.yaml` (`detector.*`), `configs/object_vocabulary.yaml`, `src/hbu/perception/detector_tracker.py`, `src/hbu/perception/vocabulary.py`, `src/hbu/live/*`, `src/hbu/live/draw.py` |
| 3 | Accurate posture and key points with a skeleton overlay | **Partly** | YOLOv8n-pose (17 key points), skeleton on the live view. | No body skeleton on analysed videos; smallest pose model; no key-point smoothing; accuracy never measured on real data. | `configs/default.yaml` (`pose.*`), `configs/safety.yaml` (`live.pose_imgsz`), `src/hbu/pose/estimator.py`, `src/hbu/assist/overlay.py`, `src/hbu/live/draw.py` |
| 4 | Hand positions, movements and interactions with nearby objects | **Partly** | MediaPipe hand landmarks, hand pose, speed, periodicity, interactions; drawn offline. | Live: only during a routine; Q12 makes it continuous. | `src/hbu/perception/hand_pose.py`, `src/hbu/interaction/*`, `src/hbu/live/task_lane.py`, `src/hbu/live/monitor.py` |
| 5 | Walking, sitting, standing, reaching and other physical activities | **Partly** | Standing, sitting, walking, lying down, bending, waving, falling. | **Reaching** missing. | `src/hbu/pose/actions.py`, `src/hbu/synthetic/skeleton.py`, `models/body_action_clf.joblib`, `scripts/train_body_actions.py` |
| 6 | Picking up, holding, placing and using objects | **Done** offline, **Partly** live | Relations near / touching / holding / using; picking up, placing. | Live only during a routine (fixed by Q12). | `src/hbu/interaction/hoi.py`, `configs/activities.yaml`, `src/hbu/live/task_lane.py` |
| 7 | Activity flow, e.g. cutting → mixing → stirring → cooking | **Partly** | Ordered timeline offline; step order inside a routine. Activities: pouring, adding ingredient, stirring, drinking, taking pill, brushing teeth, picking up, placing, idle. | Cutting, mixing, cooking missing (definitions first, Q5); routine-free flow display; no training data for food preparation. | `configs/activities.yaml`, `src/hbu/activity/*`, `src/hbu/synthetic/*`, `models/activity_clf.joblib`, `scripts/build_dataset.py`, `scripts/train_classifier.py` |
| 8 | Say clearly when an activity is unclear | **Partly** | Low-confidence windows become `idle`; unconfirmed objects shown as "kettle? (bottle)". | "Unclear" is never said; descriptions assume the tea scene. Addition B: "I can't find it" when unsure. | `src/hbu/activity/temporal.py`, `src/hbu/assist/describer.py`, `configs/strings/en.yaml`, `configs/prompt_templates.yaml` |
| 9 | Prompts, suggestions and assistance from activity, behaviour and environment | **Partly** | Feedback manager; descriptive captions; routine guidance; behaviour reminders. | Routine guidance removed (Q3); assistance = describe activity and objects; behaviour reminders kept, spoken/text setting (Q8); addition B: spoken object locations. | `src/hbu/assist/*`, `src/hbu/live/behaviour.py`, `configs/strings/en.yaml`, `configs/safety.yaml` |
| 10 | Describe the whole video analysis in text | **Missing** | Numbers, timeline, tables, prompt list. | Summary paragraph. | new `src/hbu/assist/summary.py`, `src/hbu/pipeline.py`, `src/hbu/app/api.py`, `frontend/src/components/Analyze.tsx` |
| 11 | Records of activities, observations and prompts | **Partly** | Live daily records (`outputs/records`), alert log, in-memory event log; analysis results deleted after 1 h. | Keep analyses and the live event log; 30 days; CSV export (Q9); record list. | `src/hbu/live/behaviour.py`, `src/hbu/live/monitor.py`, `src/hbu/app/api.py`, `src/hbu/app/client_api.py`, `configs/*` |
| 12 | Speed and responsiveness | **Partly** | Many speed settings; fall lane 8.6–9.1 fps alone on this laptop. | One speed profile setting; continuous full analysis (Q12) and continuous detection (A) cost speed; target = this laptop (Q10). | `configs/safety.yaml`, `configs/default.yaml`, `src/hbu/safety/config.py`, `src/hbu/live/monitor.py`, `scripts/live_merge_benchmark.py` |

### 1.2 The 4 changes to the current application

| # | Change | Status | Gap (after the decisions) | Files affected |
|---|---|---|---|---|
| C1 | Remove "Routine to follow"; analysis works without a routine | **Partly** | The pipeline runs without a routine (checked on the tea sample), but the app always sends one (default `make_tea`), live hand/object analysis needs a routine, and the Routines tab, routine card and `/task/*` routes remain. Routine code stays dormant (Q3). | `frontend/src/components/Analyze.tsx`, `Tasks.tsx`, `LiveMonitor.tsx`, `App.tsx`; `configs/default.yaml`; `src/hbu/app/api.py`; `src/hbu/live/task_lane.py`, `monitor.py`; `src/hbu/assist/stage.py` |
| C2 | Smaller Fall Monitor panel, buzzer when a fall is detected | **Partly** | Today: siren only at ALARM (60 s), stops after 5 min. Needed: buzzer from POSSIBLE FALL until dismissed (Q2); small idle panel, large "I AM OK" kept during check-in, warning, alarm (Q4). | `frontend/src/components/LiveMonitor.tsx`, `ui.tsx`, `styles.css`; `configs/safety.yaml` (`alarm.*`); `src/hbu/live/alarm.py`; `src/hbu/live/monitor.py` |
| C3 | History: text description with the table | **Missing** | Paragraph per day and period. | text builder (server side), `frontend/src/components/History.tsx` |
| C4 | Video Analysis: text description | **Missing** | Same as requirement 10. | same as requirement 10 |

### 1.3 Reference scenarios

**Food preparation (client):** person and knife are detected today; broccoli and carrot exist in
COCO; cutting board, pan, pot and most vegetables need YOLO-World; only stirring exists of the
flow; the summary sentence is missing; offline overlay lacks the body skeleton, live view lacks
object boxes.

**Finding keys (addition B):** person, table ("dining table") and handbag/backpack are COCO
classes; **keys and wallet are not**, so this scenario depends on YOLO-World, which stays optional;
keys and wallet are best-effort (N1). The phone (COCO "cell phone") works without it. Object-to-object relations
exist only as "near" between object pairs (`interaction.object_near_distance`); "on" and "next
to", searching, object finding and location announcements are missing.

---

## 2. Order of work

Principles: small, testable steps; the fall alarm keeps priority and keeps working after every
step; nothing is deleted (dormant code stays, replaced files are copied to `archive/` first).
Each step ends with `python -m ruff check .`, `python -m pytest -q`, the frontend tests
(`npm test`, from an upper-case `C:\` path) and, if the client app changed, `npm run build`.

### Step 0. Baseline (done 2026-12-20: see section 4)
- Git branch `client-requirements-2026-12`; test counts and speed recorded.

### Step 1. Analysis without a routine (C1, video part)
- Remove "Routine to follow" from Video analysis; API and `configs/default.yaml` default to no
  routine (`assist.active_task: ''`); routine code untouched (Q3).
- **Risk:** tests that assume `make_tea` as the default need updating.
- **You test:** Video analysis runs with no routine choice; activities and prompts appear.

### Step 2. "Unclear" instead of guessing (requirement 8)
- Separate *idle* from *unclear*; say "The activity is unclear"; neutral wording unless the
  object is confirmed.
- **Risk:** accuracy figures change; the evaluation reports "unclear" separately (SYNTHETIC).
- **You test:** a sample with hidden hands or the person leaving → "unclear", nothing invented.

### Step 3. Text summary of a video analysis (requirement 10, C4)
- `assist/summary.py`: what the person did, in which order, with which objects, and what was
  unclear; shown at the top of the results and stored with them.
- **Risk:** only detected facts; scene labels ("preparing food") follow the approved
  definitions (Step 15).
- **You test:** analyse the samples → the paragraph matches the timeline.

### Step 4. Records for 30 days with CSV export (requirement 11, Q9)
- Keep each analysis (summary, activities, objects, prompts; no video) and the live event log
  per day in `outputs/records/`; delete records older than 30 days (setting); CSV export of
  activities, observations and prompts; record list in History.
- **Risk:** personal data on disk (labels and text only, local only); the 30-day clean-up
  deletes the app's own records only, never other files.
- **You test:** analyse a video, restart HBU → it is listed in History; download the CSV.

### Step 5. History text description (C3)
- Paragraph per day and for the chosen period above the table.
- **Risk:** low; wording must not sound medical.
- **You test:** History → text matches the table.

### Step 6. Fall Monitor: compact panel and buzzer (C2, Q2, Q4)
- Compact idle panel; large "I AM OK" during check-in, warning and alarm; buzzer from the first
  fall detection (POSSIBLE FALL) until dismissed (`alarm.siren_max_s: 0` = no limit). Voice
  check-in and warning stay.
- Stopping (N2, to be confirmed with the client): the buzzer stops by itself only when the fall
  monitor ends the episode because the person recovered (upright for 3 s before the check-in);
  from the check-in or alarm stage on, only "I AM OK" (button, Space, both arms) stops it.
- **Risk:** safety function. Starting at POSSIBLE FALL means a quick sit-down that looks like a
  fall sounds the buzzer briefly until the recovery ends the episode. Alarm tests
  (`tests/test_live.py`, `test_fall.py`, `test_alerts.py`) and the fall demo must stay green.
- **You test:** "Test alarm" sounds until "I am OK"; the accelerated fall demo buzzes from the
  fall onwards.

### Step 7. Continuous live analysis without routines (C1 live part, Q3, Q12)
- Replace the routine lane by a continuous **analysis lane** (objects, hands, interactions,
  activities, descriptions), configurable frame skipping; hide the Routines tab, the routine card
  and the `/task/*` routes (code dormant). Fall-priority rules unchanged.
- **Risk: the largest step.** On this laptop the fall lane dropped from 8.6 to 4.9 fps when the
  routine lane ran; continuous analysis plus continuous detection (Step 8) can go lower. Fall
  timing is stable down to 2 fps in simulation, but the target stays ≥ 4 fps (the existing
  back-off). Routine tests are kept but skipped or pointed at the dormant code.
- **You test:** Live monitor with no choice made → hand and object labels appear; the on-screen
  speed stays ≥ 4 fps; the fall demo alarms on time.

### Step 8. Every visible object, live and offline (addition A, requirements 2 and 3)
- All 80 COCO classes with a configurable exclude list; continuous detection in live mode;
  labelled boxes plus skeleton on the live view and in analysed videos (`pose.enabled: true`).
- **Risk:** speed (shared with Step 7); clutter (cap the labels shown); more false objects with
  80 classes (confidence threshold setting).
- **You test:** hold up a phone, a cup, a book → labelled boxes follow them on the live view.

### Step 9. Speed profiles for this laptop (requirement 12, Q10)
- `performance.profile: low | balanced | high` (detector and pose model size n/s/m, input size,
  frame skipping), default tuned on this laptop; every value can be overridden; benchmark per
  profile.
- **Risk:** larger models are slower on a CPU; the fall lane must stay ≥ 4 fps.
- **You test:** switch the profile in `configs/safety.local.yaml`, restart, read the speed;
  `scripts/live_merge_benchmark.py`.

### Step 10. YOLO-World, optional (addition A; needed by B and the food scenario)
- Switchable open-vocabulary detector with a configurable class list (keys, wallet, cutting
  board, pan, pot, vegetables); off by default; keys and wallet are best-effort (N1); when on, it runs at a lower rate than the COCO
  detector.
- **Risk:** much slower on this CPU; extra model download (about 25–50 MB per model size); open
  vocabulary has more false detections on small objects like keys. Accuracy cannot be claimed
  without real clips (Q6).
- **You test:** switch it on, put keys and a wallet on the table → boxes labelled "keys",
  "wallet"; read the speed.

### Step 11. Better posture (requirement 3)
- Pose model size from the profile; key-point smoothing; partly visible bodies stated, not
  guessed.
- **Risk:** smoothing must not delay fall detection (fall logic keeps tested settings).
- **You test:** stand, sit, wave → steadier skeleton; fall demo unchanged.

### Step 12. Reaching (requirement 5)
- New body action "reaching"; rules plus retraining on simulated skeletons.
- **Risk:** confusion with waving; synthetic training only.
- **You test:** reach for a shelf or a cup → "reaching"; waving still "waving".

### Step 13. Object-to-object relations: on, next to, near (addition B)
- From boxes (and the table surface): **on** (bottom edge of the object inside the top part of
  the supporting surface), **next to** (side by side, similar height, small gap relative to
  size), **near** (within a distance relative to object size). Each relation has a confidence
  and is reported only above a threshold; tracked over time to avoid flicker.
- **Risk:** 2D boxes cannot always tell "on" from "in front of" (depth); low-confidence
  relations are not reported.
- **You test:** keys on a table next to a wallet → the relations list on screen shows
  "keys on table", "keys next to wallet".

### Step 14. Searching, object finding and spoken locations (addition B)
- **Searching activity:** person moving between places, looking around, reaching or picking up
  and putting back items without a goal object held (rules from Steps 7–13; definition shown to
  the owner with Step 15's definitions).
- **Object finding:** remember the last place each object was seen (location = relations from
  Step 13, time last seen).
- **Announcement:** automatically when searching is recognised, and on request with a **"Where
  are my keys?" button** (one button per searchable object; no speech recognition, N3); say e.g.
  "Your keys are on the table, next to the wallet." **Only** relations detected recently and above the
  threshold are spoken; otherwise "I can't find your keys." Uses the task voice (never during a
  fall check); spoken or text per the Q8 setting.
- **Searchable objects** (N4): keys, wallet, phone, as a configurable list.
- **Risk:** keys and wallet depend on YOLO-World (Step 10, best-effort); a wrong location is worse
  than none, so the thresholds favour "I can't find it".
- **You test:** put keys on the table next to a wallet, walk around looking for them → the
  sentence is spoken; press "Where are my keys?" → the same sentence; hide the keys →
  "I can't find your keys." With YOLO-World off: the phone still works, keys and wallet say
  "I can't find ...".

### Step 15. Food-preparation activities and activity flow (requirement 7, client scenario)
- **Before building:** proposed definitions of cutting, mixing, cooking (and searching, Step 14)
  shown to the owner for approval (Q5).
- Then: rules and simulated training data; flow shown as "cutting → mixing → stirring → cooking"
  in results and summary.
- **Risk:** needs data; "cooking" needs a pan or pot (YOLO-World, Step 10).
- **You test:** the client's reference video (Q6) → flow and sentence match.

### Step 16. Prompts and assistance without routines (requirement 9, Q8)
- Assistance = current activity and relevant objects; behaviour reminders kept; setting
  `assist.output: speech | text | both`.
- **Risk:** low.
- **You test:** live and video → prompts describe the activity and name the objects; switch the
  setting → voice on or off.

### Step 17. Single photo analysis (requirement 1, Q11)
- Upload one photo: people with IDs, objects, skeleton, relations, short description.
- **Risk:** low. **You test:** upload a photo → annotated image and text.

### Step 18. Documentation, evaluation, paper, installer
- README, client guides, `docs/EVALUATION.md` (routine sections marked as dormant), paper if
  still used, installer rebuild and verification, transfer zip, GitHub.
- **You test:** install on a clean PC or Windows Sandbox (`dist\HBU_Sandbox.wsb`).

---

## 3. Open questions

| # | Question | Status |
|---|---|---|
| Q6 | Reference food-preparation video and real clips. | Pending with the client. |
| N2 | Buzzer stopping rule (see the decisions). | To be confirmed with the client. |
| N5 | `docs/reference_overlay.png` was not found in the project folder or on the Desktop. | Please check where it was saved. |

## 4. Step 0 baseline (2026-12-20)

Branch: `client-requirements-2026-12` (from `main`, commit `e7ce64c`).

### Tests

| Check | First run | After the test fix (housekeeping) |
|---|---|---|
| Lint (`ruff check .`, `ruff format --check .`) | clean | clean |
| Python fast tests | 324 passed, **1 failed**, 3 deselected | **325 passed**, 3 deselected |
| Python slow tests (real models) | 3 passed | 3 passed |
| Frontend tests (Vitest) | 16 passed | 16 passed |

The failure was `tests/test_client.py::test_client_ui_first_run_opens_setup`: it read this
folder's `configs/client_state.local.json` (Setup completed here on 2026-12-13). The test now
runs on a temporary copy of `configs/` without `*.local.*` files; the local settings files are
unchanged (checked by SHA-256 before and after the full test run).

### Speed

`scripts/live_merge_benchmark.py --seconds 40 --routine make_tea`; REAL models, CPU, the tea
sample video (15 fps, looped, read at real-time pace); Intel Core i5-8350U. The saved cap is
`live.max_process_fps: 5.6` in `configs/safety.local.yaml` (written by the system check on
2026-12-13); "without the cap" overrides it to 30 for that run only (the file was not edited).

| Run | Phase | Fall-lane fps | Fall ms/frame | Task-lane fps | Task ms/frame | CPU % (all cores) | Memory MB |
|---|---|---|---|---|---|---|---|
| Installed HBU running, saved cap | Fall lane only | 5.92 | 79 | – | – | 76.9 | 573.6 |
| | Fall lane + Make tea | 5.00 | 120 | 3.35 | 184 | 79.5 | 727.8 |
| **Installed HBU closed, saved cap** | Fall lane only | **7.35** | 135 | – | – | 73.0 | 575.4 |
| | Fall lane + Make tea | **5.08** | 198 | **3.15** | 323 | 74.5 | 735.3 |
| **Installed HBU closed, no cap** | Fall lane only | **7.58** | 134 | – | – | 74.2 | 566.9 |
| | Fall lane + Make tea | **5.30** | 189 | **3.27** | 313 | 76.0 | 729.8 |

Notes:

- **Correction:** the first run's note said the installed HBU was "monitoring the webcam in the
  background". Its log shows about 7,900 failed attempts to open camera 0 (the first at 05:28 on
  an earlier day, retries up to 10 s apart), so it was most likely running **without** a camera
  during that run. It still used CPU.
- **The cap barely changes these numbers (7.35 vs 7.58 fps).** For a video file the cap keeps
  every 3rd frame (15 / 5.6 → step 3, at most 5 frames/s of video), yet 7.35 fps were measured.
  The likely reason (not proven): frames held back while the models load are later processed
  without waiting (catch-up), so both runs measure how fast this CPU can process. **Unclear**
  how much the cap limits the live webcam; that cannot be measured now (next point).
- **Camera unavailable on 2026-12-20:** after the measurements the installed HBU was restarted
  (19:20) but camera 0 cannot be opened by any program (DirectShow and Media Foundation tried;
  the device reports OK; Windows camera access is allowed; no app is recorded as using it).
  HBU keeps retrying every 10 s and starts monitoring as soon as the camera is available.
- Saved results: `outputs/eval/baseline_2026-12-20*.json` and `.md`.
