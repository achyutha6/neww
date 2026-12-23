# Everyday object recognition: second real-world validation, 2026-12-23

**Requirement:** recognise the common everyday objects around a person in different environments (stationery,
electronics, furniture, household and personal items, kitchen items), consistently across frames, without false
labels, separately from activity recognition. **Verdict: NOT MET.** The shipped system finds about 37 % of the
clearly visible objects in real room scenes, a phone held close to the webcam in 6 % of frames, and object
labels flicker between consecutive frames. No detection architecture was changed for this validation.

All numbers below come from real images and the scripts in this repository; nothing is synthetic. Tool:
`scripts/object_validation.py` (correct / missed / false per scene and setup, latency). Evidence files are in
`outputs/validation/` (git-ignored: they include a person): `scenes/ground_truth.json`,
`scenes/object_results.json`, `webcam_objects/phone_results.json`, `video_consistency.json`.

## Test material

| Set | What | Ground truth |
|---|---|---|
| A. Room scenes (6 images) | 5 photos from Wikimedia Commons (home desk, two views of a bedroom, open office, cluttered work desk) and 1 frame of the owner's room from the real webcam (640x480) | Clearly visible objects listed by visual inspection (one annotator), 59 objects in total; small or unclear ones marked "unsure" (counted neither as missed nor false) |
| B. Webcam, object shown to the camera (144 frames) | A guided capture asked for 16 objects one at a time, then several together. In all 18 steps the person held a **mobile phone** (back side, pink case) very close to the lens; no other object was shown | "phone" and "person" in every frame |
| C. Real video, consecutive frames (40 frames, 2.7 s) | Market vendor cutting greens (Commons, CC BY-SA 4.0) | Label stability across frames |

Photo credits: Vyacheslav Argenberg (CC BY 4.0), Chris Olszewski (CC BY-SA 4.0, two photos), Loominade (CC0),
Alexander Kachkaev (CC BY 2.0), via Wikimedia Commons. The capture in set B and these offline runs were done on
battery power; detection results do not depend on it, latencies on mains are likely a little lower.

## Results

**A. Room scenes** (recall = share of ground-truth objects found; precision = share of reported objects that are
correct; time = both detectors on one image, this laptop's CPU)

| Setup | Recall | Precision | Time |
|---|---|---|---|
| **Shipped live scan** (COCO yolov8n 320 px + YOLOE-s 416 px, household list) | **0.37** | 0.92 | 0.29 s |
| Shipped photo analysis (same models, 640 px) | 0.44 | 0.79 | 0.53 s |
| YOLOE-s without the household list | 0.51 | 0.38 | 0.55 s |
| yolov8m + YOLOE-s | 0.46 | 0.77 | 1.01 s |
| YOLOE-11l | 0.49 | 0.78 | 1.14 s |

Shipped live scan per scene: home desk 3/9 (keyboard, monitor, remote), bedroom 5/11 and 7/12 (bed, pillow,
blanket, lamp, bag...), open office 2/8 (chair, plant), cluttered desk 4/12 (chair, keyboard, laptop, monitor),
owner's room 1/7 (person only). False labels: "speaker" twice.

**B. Phone held close to the webcam (144 frames)**

| Setup | Phone found | Person found | Most frequent false labels | Time |
|---|---|---|---|---|
| **Shipped live scan** | **8 (6 %)** | 142 | **remote 47** | 0.31 s |
| Shipped photo analysis | 0 | 139 | mouse 17, remote 14 | 0.53 s |
| YOLOE-s without the list | 0 | 139 | lens 121, razor blade 69, crowbar 60 | 0.51 s |
| yolov8m + YOLOE-s | 55 (38 %) | 144 | scissors 70 | 1.00 s |
| YOLOE-11l | 1 | 139 | mouse 17, remote 14 | 1.14 s |

**C. Consistency across consecutive frames** (shipped live detectors, real video): person present in 40/40
frames (stable); "crayon" (the knife) 12/40 with 18 on/off switches, the greens 11/40 with 10 switches, "bag"
6/40 with 11 switches. Object labels are not consistent from frame to frame.

**Required object categories, what was observed (shipped live scan)**

| Category | Seen correctly | Missed | Not tested (not in any test image) |
|---|---|---|---|
| Stationery | - | pen, ruler, scissors, book (2 scenes), paper | pencil, notebook, eraser |
| Electronics | monitor (2 of 3 scenes), keyboard (2 of 3), laptop, remote | phone held close (94 % of frames), charger, cable | mouse (unclear in images) |
| Furniture | chair, bed | table (all 4 scenes with a table), shelf, door, window, blind, mirror | sofa, cupboard |
| Household | bag (2 of 3), pillow, blanket, lamp (partly), plant, picture frame (1 of 3) | bottle, bin, socket (1 of 2) | cup, glass, plate, keys, clock |
| Personal | - | glasses | wallet (not in either model's list), watch, shoes |
| Kitchen | greens (as "broccoli", flickering), basket (as "bowl") | knife | cutting board, pan, utensils |

## Why everyday objects are missed (measured)

1. **Small, fast models.** yolov8n and YOLOE-s were chosen to keep the fall monitor at >= 4 fps on this CPU.
   Larger models find more (yolov8m: phone close-up 6 % -> 38 %; room scenes up to 0.49) but take 2-4x the time
   and bring their own false labels (scissors 70 times).
2. **Small input images in the live scan.** 320 / 416 px instead of 640 px: recall 0.37 instead of 0.44.
3. **The household list is too narrow for YOLOE's names.** Correct objects were dropped because YOLOE called them
   "office desk", "decorative picture", "frame", "lamp shade", "converter", "wall clock". Mapping these names
   (measured offline): recall 0.44 -> **0.54** at 640 px, precision 0.79 -> 0.76.
4. **Viewing conditions.** Objects held very close, cut off by the frame edge or seen from the back (the phone),
   motion blur (the "pen" frame), a dim 640x480 webcam, cluttered shelves with small items.
5. **No temporal smoothing of object labels** in the live scan. Requiring 2 of the last 3 scans (measured on set
   B): false labels 49 -> 34, but the few correct phone detections also fell 8 -> 4.
6. **No "clearly visible" versus "possibly" distinction**: every label above the threshold is reported the same way.
7. **Thin or tiny objects** (pen, ruler, cable, charger, keys) are rarely found by any model tried.

## Proposed improvements (based on the measurements above; none applied)

| # | Change | Measured or expected effect | Cost / risk |
|---|---|---|---|
| 1 | Map YOLOE's names to everyday objects (desk/office desk -> table, decorative picture/frame -> picture frame, lamp shade -> lamp, converter -> charger, wall clock -> clock...) | Recall 0.44 -> 0.54 on set A (measured) | Configuration only; no speed cost |
| 2 | Live scan at 640 px (instead of 320 / 416) | Recall 0.37 -> 0.44 (measured, set A) | About +0.24 s per scan; re-check the fall monitor >= 4 fps |
| 3 | Object labels smoothed over scans and reported in two tiers: "visible" (seen in >= 2 of the last 3 scans) and "possibly" (seen once, shown with a question mark, never spoken) | False labels -31 % on set B (measured); meets "consistent labels" and "distinguish not clearly visible" | Some true detections reported later or as "possibly" |
| 4 | Larger detector (yolov8m) for the slow live scan, e.g. every 6 s | Phone close-up 6 % -> 38 %; room recall +0.02 to +0.09 (measured) | 0.67-1.0 s per scan on this CPU; must be measured against the 4 fps rule; more false labels |
| 5 | Camera and use guidance: 1-3 m from the camera, objects not covering the lens, good light, 1280x720 webcam if available | Not measured | No code |
| 6 | A small fine-tuned detector for the client's object list (pen, charger, keys, wallet, spectacles...) from labelled photos of real homes | Not measured; the only route to thin objects and "wallet" | Needs labelled data and training time |

Recommended order: 1, 3 and 2 first (configuration and a smoothing layer, measurable on these same sets with
`scripts/object_validation.py`), then 4 if the fall monitor stays >= 4 fps, then 6 for the objects no model finds.

## Next validation to run

Set B could test only the phone, because no other object was shown. For the other categories, the webcam
capture should be repeated with each object held 0.5-1 m from the camera (not against the lens) and then several
objects on a table, with the person 1-2 m away.

## Changes applied after this validation (2026-12-23, on the owner's request with a reference image)

The owner shared a reference picture (a person cutting food at a kitchen table, skeleton plus labelled boxes:
dining table, bowl, spoon, cups, bananas, bottle, orange, knife, broccoli) as the expected output.

| Change | Where | Measured effect |
|---|---|---|
| YOLOE's everyday names mapped (office desk / kitchen table / nightstand -> table, decorative picture / frame -> picture frame, lamp shade -> lamp, converter -> charger, wall clock -> clock...) and more names allowed (eraser, ruler, vegetable, fruit, spatula, ladle...) | `detector.open_vocab.live_allow_more`, `live_synonyms` | Live scan: room scenes recall **0.37 -> 0.46**, precision 0.92 -> 0.90 (no speed cost) |
| Photo and video analysis use the larger detector yolov8m at 0.25 (the live lanes keep yolov8n: fall monitor >= 4 fps unchanged) | `detector.offline_model`, `offline_conf`, `use_offline_model` | Reference image: **7 of 10** object types (before 5): dining table, bowl, cups, bananas, bottle, orange, person (+ the stool as "chair"); room scenes recall 0.44 -> 0.58, precision 0.79; about 1.5 s per photo |
| Stricter thresholds for labels often given to a phone seen up close (scissors and toothbrush 0.5, remote 0.4) | `detector.class_min_conf` | Phone close-ups: found in 63 of 144 frames (before 0-8), false "scissors" 79 -> 23 |
| "crayon" no longer shown (a false label for a knife in 3 real tests) | `live_allow` | - |
| The table box is drawn in analysed videos; up to 20 labels | overlay | As in the reference |
| A photo with only the upper body is never "lying down" / "sitting" / "standing" (bug: the reference person was called "lying down") | `hbu/photo.py` | Now "posture unclear" |

Real market video with the new setting: knife, spoon, carrot, greens and bowl now detected (knife and spoon were
missed before); cutting is still not recognised; more labels whose truth could not be checked (slipper, sandal,
hat, umbrella, suitcase, necklace); the analysis took **10 min for 23 s of video** (before 3 min): the larger
detector makes video analysis about 3x slower on this CPU.

Still open: spoon, broccoli and knife missed on the reference image; thin objects (pen, cable, keys); wallet
(in no model's list); label smoothing and "visible / possibly" tiers (proposal 3) not yet built; the live scan
is still at 320 / 416 px (proposal 2 needs a webcam speed check); a new webcam capture with the listed objects.
| "Visible" vs "possibly": live, an object is "visible" when seen in 2 of the last 3 scans (or by both detectors); else "possibly" (grey box with "?", "Possibly: ..." on the Live page, never in "Around you", descriptions, relations, picked-up events or spoken answers). Photos: confidence below 0.4 = "possibly", listed apart ("Possibly also (not clear): ...") | `behaviour.confirm_scans` / `confirm_window`, `detector.sure_conf` | Measured offline on the webcam frames (proposal 3): false labels -31 %; objects appear about one scan (3-4 s) later |

Not applied: the live scan at 640 px (proposal 2): the laptop was on battery, so the fall-monitor speed could
not be checked; it stays at 320 / 416 px until measured on mains.
