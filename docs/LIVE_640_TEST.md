# Live object scan at 640 px: test (2026-12-23)

Question: should the live object scans run at 640 px (instead of the "low" profile's 320 px COCO / 416 px YOLOE)?
Rule: keep 640 px only if the fall monitor stays >= 4 fps on the real webcam, on mains power, without any loss of
fall-detection reliability. Fall detection comes first. The app configuration is unchanged until then; the
experiment lives in `configs/experiments/live_640.yaml`, read only by the test scripts.

## 1. Object accuracy (offline, real images; independent of the power source)

Tool: `scripts/object_validation.py` (setups `shipped_live` and `live_640`). Same models, only the input size
differs. Time per scan measured on battery (only for comparing the two; absolute values on mains are lower).

| Live setting | Room scenes: found / precision (6 scenes, 59 objects) | Phone held close (144 webcam frames): raw / "visible" (2 of 3) | False labels on those frames: raw / "visible" | Time per scan (both detectors) |
|---|---|---|---|---|
| Current 320 / 416 px | 0.46 / 0.90 | 8 / 4 | 49 / 34 (mostly "remote") | 0.36 s |
| 640 px | **0.56** / 0.79 | **0 / 0** | 36 / 21 (mouse, remote) | **0.72 s** |

Mixed: 640 px finds more objects in room scenes and gives fewer false labels on the webcam frames, but its
precision on the scenes is lower, it never recognised the phone held close, and each scan takes about twice as
long (more CPU taken from the fall monitor).

## 2. Fall-detection responsiveness against the frame rate (SYNTHETIC)

The fall logic on the scripted fall scenarios at a fixed frame rate (`hbu.safety.fall_eval.evaluate_samples`,
seeds 100-101, 8 falls and 16 no-alarm runs per rate):

| Frame rate | Falls detected | False alarms (10 hard negatives) | Alarm delay after the timer |
|---|---|---|---|
| 2 fps | 8 / 8 | 0 | 0.00 s |
| 3 fps | 8 / 8 | 0 | 0.33 s |
| 4 fps | 8 / 8 | 0 | 0.25 s |
| 5 fps | 8 / 8 | 0 | 0.40 s |
| 6 fps | 8 / 8 | 0 | 0.33 s |

The fall logic is robust to the frame rate in simulation (delays under half a second). Simulated falls are
smooth; a real fast fall at a low frame rate can fall between frames, so the >= 4 fps rule stays the criterion.

## 2b. The owner's room: books, bags, shelf (offline, real webcam frames)

The owner pointed out that the books, chairs and other things beside them were not detected. Measured on 4-6
frames of the owner's room from the earlier webcam session (640x480; frames where each label appeared):

| Detector on the whole frame | Time (2 threads) | Books | Bags | Other |
|---|---|---|---|---|
| yolov8n (current fast scan) | 0.13 s | 1 / 4 | 0 | - |
| yolov8n, 4 tiles, low threshold | 0.46 s | 4 / 4 | 0 | junk (dog, traffic light, refrigerator) |
| **yolov8m, 640 px, conf 0.15-0.2** | **0.6 s** | **4 / 4** | **4 / 4** | bottle; doubtful couch, toothbrush |
| yolov8m, 4 tiles | 2.8-3.3 s | 3-4 / 4 | 0 | too slow |

Built from this (off by default, experiment `configs/experiments/scene_scan.yaml`): a **slow scene scan** with
yolov8m every 10 s (shelves and furniture rarely move), behind the same fall gate and 2-thread limit, merged into
the live view with the visible / possibly levels. With all three scans combined on 6 room frames: book 4/6,
bag 3/6, bottle 2/6, shelf 1/6. "glasses" was reported on the face in 6/6 (the person wore none): things worn on
the head are now dropped when they sit on a person. Also applied to the live scans: the stricter thresholds for
often-confused labels (scissors, toothbrush 0.5, remote 0.4), as in photos.

## 3. Webcam A/B (2026-12-23 evening, mains power, installed HBU stopped about 13 min with permission)

Tool: `scripts/live_resolution_ab.py --runs 2 --seconds 90` (full live monitor on the real webcam, no web server;
45 samples of 2 s per run; results `outputs/eval/live_resolution_ab.json` / `.md`). The installed HBU was
verified stopped (0 processes, port 8000 down) and restarted afterwards ("camera ok", MONITORING).

| Setting | Run | Fall fps median (lowest 2 s sample) | Samples >= 4 fps | Scan ms COCO / extra | CPU (all cores) | RAM max | Scans paused by the fall gate |
|---|---|---|---|---|---|---|---|
| Current 320 / 416 px | 1 | 5.46 (3.0) | 98 % | 91 / 393 | 65 % | 779 MB | 3 of 45 |
| Current 320 / 416 px | 2 | 5.0 (2.5) | 82 % | 125 / 452 | 61 % | 896 MB | 12 of 45 |
| + scene scan (yolov8m every 10 s) | 1 | 4.5 (**0.0**) | 69 % | 220 / 489 | 58 % | 1160 MB | 20 of 45 |
| + scene scan | 2 | 5.0 (1.49) | 93 % | 102 / 352 | 68 % | 1071 MB | 8 of 45 |
| 640 px scans | 1 | 4.5 (1.5) | 80 % | 281 / 721 | 61 % | 825 MB | 20 of 45 |
| 640 px scans | 2 | 5.0 (1.5) | 89 % | 274 / 668 | 63 % | 999 MB | 9 of 45 |

Objects: no object became "visible" (seen in 2 of 3 scans) in any run; the only "possibly" labels were false
(envelope, sink, dog, traffic light). No frames were saved in this test, so what the camera saw cannot be checked
afterwards; the scans were paused by the fall gate in 3-20 of 45 samples (the fall monitor dipped below 4 fps),
which also left fewer scans to confirm objects.

## Conclusion

- **No configuration keeps the fall monitor >= 4 fps in every sample**, not even the current one (lowest samples
  3.0 and 2.5 fps; earlier sessions on this laptop measured 4.5-5.4 fps with every sample >= 4, so the load varies).
- **The scene scan is not acceptable**: one 2-s sample with the fall monitor at 0 fps (a stall while yolov8m ran),
  69 % of samples >= 4 fps in run 1, and about +300 MB RAM. It stays **off**.
- **640 px is not acceptable**: lowest samples 1.5 fps in both runs, 80-89 % >= 4 fps, scans 2-3x slower. The live
  scans stay at **320 / 416 px**.
- The default configuration was not changed. Everyday objects around the person were **not** detected live in
  this test with any setting.

## Recommended next steps (measured evidence above)

1. Fall-monitor safety first: make the fall gate react within a frame (skip a scan when the last fall-lane frame
   took longer than 250 ms, instead of the 10 s average) and run the scans at below-normal thread priority; then
   repeat this A/B. The current setting already dips below 4 fps.
2. Save one frame per run (local, git-ignored) so the object results can be checked against what was in view.
3. Heavier object detection (scene scan, 640 px) only on a faster PC or with a GPU (profiles "balanced" / "high");
   on this laptop room objects are best covered by photo and video analysis, which use the larger detector.
