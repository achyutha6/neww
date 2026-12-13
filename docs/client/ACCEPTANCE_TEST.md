# Acceptance test (safe scenarios only)

Do this after installing, after moving the camera, and every few months.
**Never fall on purpose.** Lowering onto the floor is done slowly and in a controlled way,
onto a mat, with a second person standing next to you, and only by someone fit to do so.
Skip any step that does not feel safe.

| # | step | expected | ok |
|---|---|---|---|
| 1 | Start HBU from the Desktop icon | browser opens at localhost:8000/app, Live monitor shows the camera | [ ] |
| 2 | Stand in the room | your skeleton is drawn, state MONITORING, action "standing" | [ ] |
| 3 | Walk across the room, sit on a chair, stand up | actions change; **no** warning or alarm | [ ] |
| 4 | Bend to pick up an object | no warning or alarm | [ ] |
| 5 | Press **Test alarm** | siren and red banner for a few seconds, then quiet; the siren can be heard where the carers are | [ ] |
| 7 | Accelerated fall demo (no person needed): Start menu > HBU guides, then in a command prompt in `%LOCALAPPDATA%\HBU\app` run `..\venv\Scripts\python.exe scripts\live_monitor.py --source data\samples\falls\fall_no_recovery.json --time-scale 10 --port 8010` | check-in, warning, ALARM after about 6 s; siren; banner says TEST RUN (clock x10); press c to cancel -> "cancelled"; a new snapshot in outputs\alerts\snapshots | [ ] |
| 8 | With a spotter and a mat: lower yourself slowly onto the mat and lie still | after about 10 s "Are you OK?"; then **raise both arms for 2 s** -> cancelled, no alarm. (A very slow lowering may count as lying down on purpose; that is expected.) | [ ] |
| 9 | Same, then press **I am OK** at the check-in | cancelled | [ ] |
| 10 | Same, then get up and stand still 3 s | "recovered", no alarm | [ ] |
| 11 | Unplug the camera for 10 s, plug it back in | warning "camera not delivering frames", then monitoring resumes by itself (within about 1 minute) | [ ] |
| 12 | Close the HBU browser tab, reopen localhost:8000/app | still monitoring | [ ] |
| 13 | Restart the PC (if auto-start chosen) | HBU starts after login | [ ] |
| 14 | Routines tab: run Make tea on the sample `tea_normal` | all five steps done, "Your tea is ready" | [ ] |
| 15 | Run Brush teeth on `brush_skip_brush` and Take medicine on `medicine_double_dose` | "skipped: brushing"; "Do not take a second dose" | [ ] |
| 16 | Live: start Make tea, pick up a cup at the table in view | hand chip "holding cup", the checklist advances when steps are seen (real-camera accuracy not guaranteed) | [ ] |
| 17 | During step 16 press **Test alarm** | siren and red card; task messages pause until it ends | [ ] |

Do **not** test a full alarm with a real person lying on the floor for 60 s unless the
spotter is there; the demo in step 7 tests the alarm safely.

Tested by: __________________  Date: __________  Camera position: ________________
