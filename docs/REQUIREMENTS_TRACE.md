# Abstract to implementation: traceability

Every capability named in the project abstract, where it is implemented, how it was checked, and
what is still unverified. "SYNTHETIC" means simulated data or scripted timelines; no result in
this repository comes from real recordings of the monitored person.

| Abstract | Implementation | Evidence | Status / limits |
|---|---|---|---|
| Live camera monitoring | `hbu/live/camera.py` (one capture thread, newest frame, reconnect), `hbu/live/monitor.py` | 5-minute webcam run (EVALUATION K, REAL) | Tested on one laptop webcam only |
| Detect humans | YOLOv8n-pose (fall lane), YOLOv8n person boxes (task lane) | Fall evaluation H (SYNTHETIC skeletons); slow tests with the real models | Real-room accuracy not measured |
| Detect surrounding objects | YOLOv8n + ByteTrack (`perception/detector_tracker.py`); behaviour object scan every 3 s (`live/behaviour.py`) | Tea / medicine / brush evaluations (SYNTHETIC perception); scan runs on real frames at ~33 ms | A kettle or a pill bottle are not COCO classes (look-alikes + optional VLM check) |
| Human-object interactions: holding, touching, picking up, using | `interaction/hoi.py` (near / touching / holding / using with hysteresis), activities `picking_up_object`, `placing_object` | Activity evaluation A-C, task tracking D (SYNTHETIC) | |
| Daily activities: walking, sitting, standing | Body actions (`pose/actions.py`: standing, sitting, walking, lying down, bending, waving, falling) | Body-action evaluation H (SYNTHETIC, hybrid 0.986) | |
| Working, using mobile phones | Behaviour layer: `working_at_computer`, `using_phone`, `reading` from objects near the hands / face | `tests/test_behaviour.py` (scripted geometry) | Real phone / laptop detection **not measured** (no real images in the project) |
| Body movements, posture | Time-based pose features (torso angle, drop speed, motion), `pose/features.py` | Fall and body-action evaluations (SYNTHETIC) | |
| Activity patterns, interaction sequences | Task state machines (Make tea, Take medicine, Brush teeth): order, skipped, repeated steps | Evaluations D, G, I, J, L (SYNTHETIC) | Live tea guidance needs ~5 frames/s (this laptop: ~3) |
| Behavioural changes over time | Daily records + "less active than usual" against the person's own previous days | `tests/test_behaviour.py` | Needs >= 3 previous monitored days; a simple rule, not a model |
| Possible falls | Fall state machine with check-in, warning and alarm, injury indicators, siren, voice, red screen | Evaluation H: precision / recall 1.0, 0/50 hard-negative alarms (SYNTHETIC) | Real falls never tested (never fall on purpose) |
| Prolonged inactivity | Behaviour layer: 30 min without movement -> spoken check -> note on the dashboard | `tests/test_behaviour.py` | Calm reading or dozing can trigger it |
| Abnormal behavioural patterns | Skipped / out-of-order / repeated routine steps (e.g. a second dose), hot-kettle warning, inactivity, less active than usual | Evaluations D, G, I (SYNTHETIC), unit tests | Rule-based; no learned anomaly model |
| AI-based smart prompt generation | Task feedback manager (priority, cooldown, no repeats) + adaptive VLM prompts (`vlm/`); behaviour prompts with context wording (activity, duration, time of day, repeat) | Feedback evaluation E (SYNTHETIC); unit tests | The VLM runs as an offline mock unless an API key is added on purpose |
| Break reminders for prolonged sitting / working | `sit_break_min` 45, `work_break_min` 50, `phone_break_min` 30, quiet hours, no prompts during routines or fall checks | `tests/test_behaviour.py` | |
| Alerts for falls and concerning events | Siren, banner, voice on this PC; alert log with one snapshot per alarm | `tests/test_alerts.py`, `tests/test_live.py`, verify_installer fall demo | **Local only: nobody outside the room is alerted** (email removed on purpose) |
| User-friendly interface | Client dashboard (7 tabs: Live monitor, Task assistant, History, Upload and results, Setup, System check, Help), WCAG AA colours | AppTest UI tests; screenshots `docs/figures/ui_*.png` | Not tested with users (template: `docs/user_study_template.md`) |
| Display footage, detections, activities, interactions, behaviour results, prompts, alerts | Live stream with skeleton and labels; chips (body, activity, hands, fall state); behaviour card; checklist; event log | UI tests | |
| Activity records and event history | Event log (live), alert log `outputs/alerts/alerts.jsonl`, daily activity records `outputs/records/`, History tab | Unit and UI tests | Records only while the live camera monitors |
| Monitor system performance | System check (camera fps, sleep, audio), status fps / ms, slow-lane warning, live benchmark | EVALUATION K and L | |

Applications named in the abstract (elderly assistance, healthcare support, workplace, smart
environments) are possible uses; the system is an assistive aid, **not a medical device**.

## Client requirements (docs/CLIENT_REQUIREMENTS.pdf, plan docs/IMPLEMENTATION_PLAN.md), status 2026-12-22

"SYNTHETIC" = simulated data; nothing below was measured on real recordings unless it says REAL.

| # | Requirement | Implementation (step) | Evidence | Status / limits |
|---|---|---|---|---|
| 1 | Detect and identify people (live, images, videos) | IDs live and in videos; single photo analysis `hbu/photo.py`, `POST /analyze/photo` (17) | tests/test_photo.py (fake models + real models on a SYNTHETIC frame) | Done; real photos not tested here |
| 2 | Detect surrounding objects | All 80 COCO classes + `detector.exclude` (8); live scan every 3 s with labelled boxes (8, 9); optional YOLO-World for keys, wallet, pan, pot, cutting board (10) | tests/test_objects_live.py, tests/test_open_vocab.py | Done; on this webcam no phone/cup was detected in 3 runs (cause unclear); YOLO-World not installed here |
| 3 | Posture and key points with a skeleton | Skeleton live and in analysed videos (8); smoothing for drawing and actions only (11); partly visible bodies stated (11), also bending/lying with only the upper body in view (acceptance check); model size per profile (9) | tests/test_posture.py; fall timing identical with smoothing (SYNTHETIC) | Done; accuracy on real people not measured |
| 4 | Hands and interactions | Live: hand position, movement and held object from the pose key points (`HandWatcher`); videos: MediaPipe hands + interactions | Evaluations A-E (SYNTHETIC) | Live analysis OFF by default (Step 7b: fall monitor < 4 fps with it on this laptop) |
| 5 | Walking, sitting, standing, reaching | Body action "reaching" (12) | Body actions SYNTHETIC: reaching recall 1.00, overall 0.986 (hybrid) | Done (SYNTHETIC only) |
| 6 | Picking up, holding, placing, using | Videos: interaction relations and activities; live: in the hand, picked up / put down on each fresh scan | Evaluations A-E (SYNTHETIC) | Done offline; live only with the optional analysis |
| 7 | Activity flow (cutting -> mixing -> stirring -> cooking) | PROPOSED definitions docs/ACTIVITY_DEFINITIONS.md; rules; flow in summary and Analyze page (15) | SYNTHETIC cooking scene: flow in order; routine accuracy unchanged (0.9401) | Definitions await approval (Q5); no real clip (Q6); pan/pot need YOLO-World |
| 8 | Say "unclear" | `unclear` fallback, hands not visible, posture with legs out of view (2, 11) | tests; evaluation unclear_rate | Done |
| 9 | Prompts and assistance | Live description of activity and objects (16); behaviour reminders; spoken object locations (14); `assist.output` speech / text / both (14, 16) | tests/test_assistance.py, tests/test_finder.py | Done |
| 10 | Text description of a video | Summary paragraph incl. relations, flow and the scene sentence ("The person is cutting vegetables and preparing food.") (3, 13, 15) | tests/test_summary.py | Done |
| 11 | Records for 30 days, CSV | `hbu/records.py` (4); live prompts and observations (objects around, picked up / put down) recorded | tests/test_records.py | Done; labels and text only, never video |
| 12 | Speed | Speed profiles low / balanced / high (9); fall-priority gate and thread limit (7b) | Video benchmark `low` (installed HBU running): fall lane 6.45 fps, min 5.0 with the scan | `low` not re-measured on the webcam; Step 8's 1 s scan failed the 4 fps rule there (73 %); balanced / high not measured |
| A | Every visible object | Steps 8, 10 | as 2 | as 2 |
| B | Finding objects ("Your keys are on the table, next to the wallet.") | Relations on / next to / near (13); finder, "Where are my ...?" buttons, searching (PROPOSED rule) (14) | tests/test_relations.py, tests/test_finder.py | Keys and wallet need YOLO-World (best-effort, N1); not tested on real scenes |
| C1-C4 | Changes to the app | No routine choice; live analysis (off by default); compact fall panel and buzzer until I AM OK; History in words; video summary (1, 3, 5, 6, 7) | tests per step | Routines dormant (Q3); N2 buzzer rule to be confirmed |

Re-run the whole check with `python scripts/acceptance_check.py` (results in docs/ACCEPTANCE.md).
