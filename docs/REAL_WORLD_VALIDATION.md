# Real-world validation (webcam and one real video), 2026-12-23

Version under test: commit `4279850` (development copy, port 8100), plus one defect fix found during the test
(see "Defect found and fixed"). The installed HBU in AppData was stopped only for the test (about 4 min 46 s;
verified stopped, then restarted: "camera ok", MONITORING, startup shortcut unchanged). It was not modified.

**Synthetic test results are not used as evidence here.** Every verdict below comes from the real webcam
session or the real video. Evidence files (`outputs/validation/`, git-ignored, never committed because they
show a person): `results.json` (status sampled every second), annotated frames `<phase>.jpg`, the video run
`cooking_run/` (annotated video and `log.json`). Script: a guided session where a voice on the laptop said what
to do in each phase (about 10 s each); nobody was asked to fall or lie down.

## Conditions

- Laptop: Intel Core i5-8350U (8 logical cores), no GPU, on mains power; webcam: integrated, DirectShow,
  640x480, brightness about 105/255.
- **What the camera saw:** during the whole session the person stayed seated very close to the laptop, with only
  the head and shoulders in view (frames `1_standing.jpg` to `12_objects_around.jpg`). The guided movements
  (stand, sit, bend, walk, raise a hand, hold and put down a phone or cup) were **not performed in front of the
  camera**. Tests that need them are therefore **NOT TESTED** (no evidence either way), not FAIL.

## Results

| # | Test | Expected | Actual (evidence) | Verdict |
|---|---|---|---|---|
| 1 | Human detection and skeleton | Person found with an ID, skeleton drawn | Person #1 found in every sample (139 samples); skeleton drawn on the visible head and shoulder key points; "partly visible: arms and hips and legs not visible" shown instead of a guessed posture (frames 1-12) | **PASS** for detection and overlay; whole-body skeleton NOT TESTED (body not in view) |
| 2 | Sitting, standing, bending, walking | The posture of each phase | "unclear" in every phase, because hips and legs were out of view; the system did not guess (requirement 8) | **NOT TESTED** (movements not performed in view) |
| 3 | Left/right hand position and movement | Hands with position, moving / still | Hands out of view in phases 1-12; at the end, when the hands came into view: "left low; right low", once "right low moving" (`results.json`, phases 13-14) | **PARTLY WORKING**: reported when the wrists were visible; the "raise right hand" and "move both hands" phases were not performed in view |
| 4 | Holding a real phone or cup | "holding phone" / "cup in the hand" | No phone or cup in view in any sample (frame `8_holding_phone.jpg`: hand under the chin) | **NOT TESTED** |
| 5 | Picking up and putting down | "picked up the phone", "put down the phone" events | No such events (no object handled in view) | **NOT TESTED** |
| 6 | Household objects (chairs, tables, phones, bottles...) | Objects in the room named | The room shows shelves, many books, bags and packets, a door, a window grille, a switch board. Live: only "tv" once (phase 3, probably false). Offline on frame 1 with the shipped models: COCO yolov8n found only the person (320, 416, 640 px); YOLOE-s found "glasses" (on the face, doubtful) and a bottle or handbag | **FAIL**: detection of the room's objects is weak with the shipped small models |
| 7 | Nearby-object descriptions | "Around you: ..." with the real objects | Description was "You are unclear." (defect, fixed below); no objects around the person were listed | **FAIL** (follows from 6); wording defect fixed |
| 8 | Fall monitoring and alarm | Buzzer on test alarm, stops on I AM OK; no false alarm | Test alarm: buzzer on in all 6 samples, then "I AM OK" (`cancel: I am OK (validation)`): buzzer off in all 5 samples; state MONITORING throughout, no false fall alarm during the whole session (about 4 min). A real fall was **not** tested (project rule: never ask anyone to fall) | **PASS** for the alarm path and no false alarm; fall detection itself NOT TESTED in the real world |
| 9 | Speed and CPU | Fall monitor >= 4 fps | Fall monitor 4.5-5.4 fps (median 5.0-5.4 per phase), 100 % of samples >= 4 fps; CPU of the HBU process 65-80 % of the whole CPU (both object scans on) | **PASS** (4 fps rule); CPU use is high |

### Real food-preparation video

Clip: "Cutting Vegitable In A Market" (Wikimedia Commons, CC BY-SA 4.0, 23 s, 1920x1080): a market vendor cuts
leafy greens over a basket, then a wide view of the market with several people. It is real footage, but not a
kitchen (no stove, pan or cutting board). Analysed with the real models (`scripts/run_video.py --perception
real`): 3 min 10 s for 23 s of video (2 frames/s; detection about 430 ms per frame).

| Item | Expected | Actual | Verdict |
|---|---|---|---|
| Person | Detected | People detected with skeletons, several in the wide view (frames `cook_a.jpg`, `cook_b.jpg`) | **PASS** |
| Knife | Detected | Not detected (a thin knife in the hand; probably reported as "crayon") | **FAIL** |
| Vegetables | Detected | The greens reported as "broccoli" | **PARTLY WORKING** (found, named loosely) |
| Cutting board / utensils | Detected | No cutting board in the clip; the basket reported as "bowl" | **NOT TESTABLE** with this clip (bowl PARTLY) |
| False objects | None | hat, handbag, umbrella, necklace, "glasses" on a face | **FAIL** (false labels) |
| Activity | Cutting | "picking up / putting down the broccoli", then "unclear" for 11 s (hands not visible); no flow | **FAIL** (cutting needs a detected knife) |
| Summary text | "The person is cutting vegetables and preparing food." | "The person was seen picking up the broccoli, then putting the broccoli down ... The activity was unclear for 11 s in total because the hands were not visible." | **FAIL** for the scene sentence; the summary only states what was detected (no invented cutting) |

## Defect found and fixed

- With the posture unclear, the live description said **"You are unclear."** Fixed in `LiveMonitor.describe`: it
  now says e.g. "I can't tell your posture: hips and legs not visible." (test in `tests/test_assistance.py`).
  No other code was changed.

## What limits the real-world results (measured, not assumed)

- **Small object detectors.** On the same real frame (640 px, 4 threads): yolov8n (shipped) found only the
  person; yolov8s (0.31 s) a couch; yolov8m (0.67 s) two books and a bottle; YOLOE-11l (1.24 s) a shelf, a
  socket, a cup and two handbags. Larger models find more, but cost 3 to 12 times the time per scan on this CPU,
  and some of their labels were still wrong (a toothbrush, "glasses" on a face).
- **Webcam resolution and distance.** 640x480 from a laptop lid: books and packets on a shelf are a few pixels
  high.
- **Thin objects** (a knife, a pen) are rarely detected by any of the models tried.

## Recommendations (for the owner's decision; nothing applied)

1. Repeat the session with the whole body in view, about 2-3 m from the camera, following the voice, and with
   a phone and a cup handled in view: tests 2-5 can only be judged that way.
2. Try a larger detector on a faster PC (the `balanced` / `high` profiles), or yolov8m for the live object scan
   at a slower interval on this laptop, and re-measure the fall-monitor rate (must stay >= 4 fps).
3. For the client's reference scenario, a kitchen video with a visible knife and cutting board is needed (Q6);
   the market clip cannot show it.
4. Do not present object detection or food-preparation recognition as working in real conditions yet.
