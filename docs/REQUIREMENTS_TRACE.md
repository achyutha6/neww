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
