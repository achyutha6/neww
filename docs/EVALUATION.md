# Evaluation

Regenerate everything with `python scripts/evaluate.py` (about 30 min on a CPU laptop;
`--quick` uses 2 instead of 5 test sessions per variant; `--live-cached` takes section K from the
last `scripts/live_merge_benchmark.py` run, `--no-live` skips it). Outputs land in `outputs/eval/`:
`results.json`, `results.md`, `confusion_hybrid.png`, `ablation_f1.png`, `latency.png`,
`timeline_example.png`, `timeline_medicine.png`, `failures/*.jpg`, and per-run VLM logs.

Three routines are evaluated and **reported separately**: tea making (sections A–F), taking
medicine (G) and brushing teeth (I). The fall monitor is section H, frame-rate robustness J, and
the frame rate of the combined live pipeline on this laptop K (the only section measured with
real models and real time). The 5-minute camera run is reported at the end.

## Data: what is synthetic and what is not

| Data | Size | How labels were produced |
|---|---|---|
| Classifier training set (`data/datasets/train.npz`) | 18,115 windows from 200 sessions: tea (5 variants × seeds 0–19) + medicine (3 × 20) + brush teeth (2 × 20) | From the simulator script (each frame's scripted activity); window label = majority label |
| Held-out tea sessions | 25 sessions (5 variants × seeds 1000–1004), 13,098 frames | Same simulator, unseen seeds (different layouts, timings, stirring radius, noise) |
| Held-out medicine sessions | 15 sessions (3 variants × seeds 1000–1004), 5,424 frames | Same simulator, unseen seeds |
| Held-out brush-teeth sessions | 10 sessions (2 variants × seeds 1000–1004), 1,998 frames | Same simulator, unseen seeds |
| Fall scenarios (`data/samples/falls/`) | 12 scripted skeleton scenarios × seeds 100–104 × 3 and 10 fps = 120 runs | Scripted fall start, expected outcome and timer |
| Body actions | 47,855 frames from held-out skeleton seeds 100–104 | Scripted per-frame action |
| Feedback annotation (`data/annotations/tea_feedback_expected.yaml`) | 4 canonical sessions, 15 expected messages | Written by the developer from the scenario timings **before** the results were seen; not a user study |
| Real clips (`data/labeled/<routine>/`, `data/labeled/falls/`) | **0** | — (see `docs/RECORDING_GUIDE.md`, `docs/FALL_RECORDING_GUIDE.md`) |

**Every activity, task and feedback number below is SYNTHETIC.** The simulator replays
perfect boxes and landmarks plus mild noise (1.5 px box jitter, 1 px landmark jitter, 2 %
dropped detections). Real detector errors, occlusions, lighting, other people and real
motion variety are absent, so these numbers are an upper bound for the downstream logic,
not an estimate of real-world accuracy.

## Metrics

- **Activity:** per-frame accuracy, macro-F1, per-class precision/recall over all held-out
  frames. Segments are produced online and evaluated after the run (with the configured
  minimum-duration smoothing).
- **VLM ablation:** at every trigger, does the VLM's `activity` equal the ground-truth
  activity of that frame? Only meaningful with a real backend; with the offline mock (which
  echoes the hypothesis) only call counts and prompt sizes are reported.
- **Efficiency:** wall-clock FPS and mean per-stage latency (`StageTimer`); VLM calls per minute
  with event triggers vs a fixed 1-call-per-second baseline (`vlm.triggers.every_n_frames`).
  Real-perception latency is timed on a real photo after 3 untimed warm-up frames.
- **Task tracking:** a ground-truth step counts as detected if the state machine completes
  it at any time. Delay = detection time − the scenario's step end (negative = earlier).
  "Issue detected" = the stirring skip is reported as *missed* (skip_step), or the tea-before-water
  order is reported as *out_of_order* (out_of_order).
- **Medicine (section G):** the same activity and step metrics. "Issue detected" = the
  forgotten pill is reported as *missed* (forgot_pill), or the second pill raises the
  *repeated* safety alert (double_dose). A false issue is any other issue. Alert delay = alert
  time − the first ground-truth frame in which the second pill is at the mouth. There is no
  expected-feedback annotation for medicine; the report lists what was said instead.
- **Macro-F1** averages over the activities that occur in the evaluated data (ground truth or
  prediction), so medicine's `taking_pill` does not add a meaningless 0 to the tea average.
- **Feedback:** an expected message is matched when an emitted message has the same category,
  contains the text, and falls in the time window. Recall = matched / expected. Precision is
  computed only for the `normal` session, the only one annotated completely. Also counted:
  forbidden messages, repeated texts and messages held back (each distinct message once per reason).

## How the results changed during development

The first full evaluation run exposed three problems that were fixed in code. The
annotation and the test seeds were **not** changed:

1. Each window's label was attributed to its newest frames, so segment boundaries lagged
   by half a window (per-frame hybrid accuracy 0.731). With centre alignment it is 0.914; both
   rows are still reported (the "no centre alignment" row).
2. Steps proven by an activity completed while the activity was still running ("Done:
   pouring water" during pouring). They now complete when the activity segment ends.
   Recall on the fully annotated session went from 0.167 to 0.667.
3. A finish message arriving in the same frame as a correction could be held back until
   after the video ended. Both now go out as one message.

Adding the medicine routine (2026-12-07) added an activity (`taking_pill`), a feature
(`hand_near_face`) and two objects (`jug`, `pill_bottle`), so the classifier was retrained on
tea + medicine sessions. Tea results before → after, same test seeds: classifier accuracy
0.932 → 0.929, hybrid 0.914 → 0.914 (macro-F1 0.919 → 0.920), steps still 115/115. Before the
medicine evaluation was run, a rule-only check found the double-dose alert missing: the
"same action flickering" guard required 2 s between completion and a new segment, longer
than the real gap after recognition lag. It was lowered to 1 s, which still blocks
a flickering label (a flickered segment starts at or before the completion frame).

Merging the fall monitor and adding the brush-teeth routine (2026-12-11) added the activity
`brushing_teeth`, so the classifier was retrained on tea + medicine + brush sessions (same test
seeds). Tea: classifier accuracy 0.929 → 0.927, hybrid 0.914 → 0.904 (macro-F1 0.920 → 0.910);
steps still 115/115 with every issue detected. Medicine: hybrid 0.940 → 0.935. The brush routine's
first version accepted "toothbrush near the face" as brushing, which fired while the hand was
still moving to the mouth (a false out-of-order report in a test run); it now requires the
`brushing_teeth` activity.

The live task lane (section J) was first run at 3 frames/s; stirring (about 1–2 strokes per
second) cannot be seen reliably at that rate and several randomised tea sessions failed, so the
lane moved to 5 frames/s with object detection on every second frame. Section L then made the
simulation honour the detection and hand intervals (before, simulated perception "saw" every
frame, so that setting had never really been tested): detecting only every 0.4 s lost the moving
spoon in 3 of 15 tea sessions. The lane now detects on every lane frame. Brushing and medicine stay
fully correct at 2 frames/s, so they run at 2 (`tasks.routine_fps`), which leaves more CPU to the
fall monitor (REAL: 7.7 instead of 4.9 fall-lane frames/s on the development laptop). Dropping
frames below the configured rate is what hurts tea most (1/15 when 2.5 of 5 frames/s are reached),
so lowering the nominal rate is the safe way to save CPU, not a busy-time cap.

## Reading the remaining misses

- *normal* "Next: add sugar" (15.1 s, window from 15.5 s) and "Next: stir" (20.9 s, window from
  21.5 s), and *out_of_order* "before pouring water" (6.1 s, window from 6.5 s): the system
  confirms a spoon transfer when the spoon enters the cup. The annotation windows start
  at the scenario's step end, which includes about 1 s of tapping the spoon. These are timing
  mismatches of under 1 s, counted as misses.
- *skip_step* "Your tea is ready": the text is emitted (at 30.6 s) but inside the combined
  correction message ("It looks like you skipped: stirring. Your tea is ready. Enjoy!"), whose
  category is correction rather than the annotated guidance.

## Failure cases

`outputs/eval/failures/` holds annotated frames from the longest wrong stretches of the
example session. The confusions are mostly at boundaries:
adding_ingredient ↔ picking_up (spoon pick-up looks like the start of a scoop), stirring →
adding_ingredient during the first second of stirring (periodicity needs about one motion window
to build up), and idle ↔ placing/adding at the edges of hand movements. See the confusion
matrix: stirring recall 0.833, with 220 stirring frames predicted as adding_ingredient.

## Limitations

- **No real data yet.** Results on real video will be lower; recording 5–10 clips per
  `docs/RECORDING_GUIDE.md` is the most important next step.
- **No real VLM evaluated.** The adaptive-vs-static ablation needs `ANTHROPIC_API_KEY` or the
  local SmolVLM backend; the reported prompt sizes and call counts are real, the accuracy is not
  measured.
- **Hybrid fusion does not beat the classifier on synthetic data** (tea macro-F1 0.920 vs 0.934;
  medicine 0.941 vs 0.942).
  The fusion weight (`activity.rule_weight` = 0.5) was not tuned, and should not be tuned on
  these test seeds. The rules are kept for their human-readable evidence, which feeds prompts
  and messages; whether they help on real video is untested.
- **2-D geometry.** No depth: a hand in front of an object can look like contact. Kettles and
  tea containers are COCO proxies (bottle, bowl) until a VLM confirms them.
- **Efficiency varies with machine load.** Repeated runs on this laptop differed by about 2× (full
  synthetic pipeline 24–52 FPS; real perception 113–223 ms per frame), depending on concurrent work.
- **The double-dose alert comes after the second pill reaches the mouth** (1.6–1.9 s later in
  the simulated sessions): the activity must be recognised before it can be called a repeat.
  It warns before the pill is swallowed with water; it cannot stop the pill being raised.
- **Medicine on real video is untested.** A pill is far smaller than anything the detector
  sees; the pill step relies on an empty hand at the mouth. Any other hand-to-mouth gesture
  (eating, wiping the mouth) could look the same. COCO has no pill bottle: with the medicine
  routine active, every detected `bottle` is treated as the pill bottle (a water bottle too).
- **The live task assistant is too slow on this laptop.** In the 5-minute camera run with both lanes
  (end of this file) the fall lane averaged 4.56 frames/s (minimum 3.59) and the task lane only
  1.22 frames/s, because it backs off whenever the fall lane drops below 4 frames/s (fall priority).
  Section J shows that the tea routine needs about 4–5 frames/s in the lane (at 3 reached, 1–3 of 3
  tea sessions per variant were fully correct). Live tea guidance therefore needs a faster PC or a
  lower fall-lane rate; brush teeth and take medicine were correct at every tested rate.
- **Fall results are scripted.** Section H shows that the monitor follows its specification on
  scripted skeletons, not how often real falls are detected.
- **The feedback annotation is the developer's own,** not users' judgements; the questionnaire in
  `docs/user_study_template.md` is the instrument for a real study.

## Results (copied verbatim from outputs/eval/results.md; generated by scripts/evaluate.py, 2026-12-12 22:31)

## A. Activity recognition (SYNTHETIC, held-out sessions, per-frame)

Test seeds: [1000, 1001, 1002, 1003, 1004], variants: normal, skip_step, out_of_order, no_sugar, rushed.

| mode | frames | accuracy | macro-F1 |
|---|---|---|---|
| rules | 13098 | 0.631 | 0.643 |
| classifier | 13098 | 0.927 | 0.932 |
| hybrid | 13098 | 0.904 | 0.910 |
| hybrid, no centre alignment | 13098 | 0.722 | 0.732 |

Per variant (hybrid):

| variant | accuracy | macro-F1 |
|---|---|---|
| normal | 0.904 | 0.913 |
| skip_step | 0.910 | 0.915 |
| out_of_order | 0.903 | 0.907 |
| no_sugar | 0.899 | 0.903 |
| rushed | 0.903 | 0.914 |

Per class (hybrid):

| activity | precision | recall | F1 | support |
|---|---|---|---|---|
| pouring | 0.919 | 0.987 | 0.952 | 1075 |
| adding_ingredient | 0.803 | 0.962 | 0.876 | 2376 |
| stirring | 0.979 | 0.811 | 0.887 | 1376 |
| drinking | 0.950 | 0.950 | 0.950 | 780 |
| picking_up_object | 0.945 | 0.910 | 0.927 | 2914 |
| placing_object | 0.861 | 0.920 | 0.889 | 1730 |
| idle | 0.948 | 0.841 | 0.891 | 2847 |

## B. VLM prompt ablation (SYNTHETIC rendered sessions)

Backends available: ['mock']; real backend: None.

| prompt | VLM calls | mean prompt tokens (approx) | mean latency ms | VLM answer accuracy |
|---|---|---|---|---|
| static | 27 | 125.0 | 0.1 | not measured: only the offline mock backend is available |
| adaptive | 27 | 406.5 | 0.1 | not measured: only the offline mock backend is available |

Adaptive templates used: {'activity_verification': 2, 'object_guidance': 4, 'general_description': 10, 'task_step_check': 12}

## C. Efficiency (CPU)

Synthetic tea session of 38.7 s: 97.1 FPS for the full pipeline with simulated perception and the mock VLM.

| stage | mean ms / frame |
|---|---|
| perception | 0.278 |
| interaction | 0.793 |
| activity | 2.659 |
| description | 3.811 |
| feedback | 0.211 |

VLM calls per minute: event-triggered 20.17, fixed 1 Hz baseline 45.0.

Real-model perception (YOLOv8n + ByteTrack + MediaPipe hands) on ultralytics/assets/zidane.jpg resized to 640 px: mean 102.571 ms, p95 119.113 ms per frame over 40 frames (device cpu).

## D. Tea task tracking (SYNTHETIC)

| variant | sessions | GT steps | step detection | mean delay s | median abs delay s | false completions | issue detected | runs with false issue |
|---|---|---|---|---|---|---|---|---|
| normal | 5 | 25 | 1.000 | 0.3 | 1.2 | 0 | n/a | 0 |
| skip_step | 5 | 20 | 1.000 | 0.07 | 1.2 | 0 | 1.000 | 0 |
| out_of_order | 5 | 25 | 1.000 | 0.29 | 1.2 | 0 | 1.000 | 0 |
| no_sugar | 5 | 20 | 1.000 | 0.64 | 1.2 | 0 | n/a | 0 |
| rushed | 5 | 25 | 1.000 | 0.27 | 1.2 | 0 | n/a | 0 |

## E. Feedback appropriateness (SYNTHETIC, hand-annotated expectations)

Annotation: `data/annotations/tea_feedback_expected.yaml` (developer annotation from the synthetic scenario script (not a user study)).

| session | emitted | non-descriptive | expected | recall | precision (non-descriptive) | forbidden | repeats | suppressed |
|---|---|---|---|---|---|---|---|---|
| normal | 9 | 6 | 6 | 0.667 | 0.667 | 0 | 0 | {'cooldown': 6, 'duplicate': 0, 'quiet': 0, 'rate_limit': 1} |
| rushed | 9 | 7 | 3 | 1.000 | n/a | 0 | 0 | {'cooldown': 7, 'duplicate': 2, 'quiet': 0, 'rate_limit': 0} |
| skip_step | 7 | 5 | 3 | 0.667 | n/a | 0 | 0 | {'cooldown': 5, 'duplicate': 0, 'quiet': 0, 'rate_limit': 3} |
| out_of_order | 10 | 8 | 3 | 0.667 | n/a | 0 | 0 | {'cooldown': 9, 'duplicate': 1, 'quiet': 0, 'rate_limit': 0} |

## F. Real clips

No annotated real tea-making clips: no real-data results reported (see docs/RECORDING_GUIDE.md).

## G. Take-medicine routine (SYNTHETIC, reported separately)

Routine `take_medicine_reminder`: pour water -> take one pill -> drink. Test seeds: [1000, 1001, 1002, 1003, 1004], variants: normal, forgot_pill, double_dose. The simulated jug and pill bottle carry COCO labels (vase, bottle) and are mapped by the routine's object_overrides.

Activity recognition (per frame):

| mode | frames | accuracy | macro-F1 |
|---|---|---|---|
| rules | 5424 | 0.674 | 0.707 |
| classifier | 5424 | 0.937 | 0.940 |
| hybrid | 5424 | 0.935 | 0.937 |

Per class (hybrid):

| activity | precision | recall | F1 | support |
|---|---|---|---|---|
| pouring | 0.933 | 0.977 | 0.955 | 645 |
| drinking | 0.955 | 0.949 | 0.952 | 468 |
| taking_pill | 0.947 | 0.954 | 0.950 | 432 |
| picking_up_object | 0.960 | 0.937 | 0.948 | 1572 |
| placing_object | 0.860 | 0.922 | 0.890 | 732 |
| idle | 0.940 | 0.912 | 0.926 | 1575 |

Task tracking (hybrid). Issue detected = the missed pill (forgot_pill) or the double-dose alert (double_dose). Alert delay = alert time minus the moment the second pill reaches the mouth.

| variant | sessions | GT steps | step detection | median abs delay s | false completions | issue detected | runs with false issue | alert delay s |
|---|---|---|---|---|---|---|---|---|
| normal | 5 | 15 | 1.000 | 1.2 | 0 | n/a | 0 | n/a |
| forgot_pill | 5 | 10 | 1.000 | 1.27 | 0 | 1.000 | 0 | n/a |
| double_dose | 5 | 15 | 1.000 | 1.27 | 0 | 1.000 | 0 | [1.6, 1.8, 1.73, 1.87, 1.73] |

What the assistant said in the canonical sessions (seed 0, no randomisation):

*normal* (ground-truth step ends: pour_water 7.9 s, take_pill 14.9 s, drink 21.2 s; repeated texts: 0)

- 0.0 s [guidance] Reminder: it is time for your medicine. First: pour a glass of water from the jug.
- 5.9 s [descriptive] You are pouring water into the cup.
- 9.3 s [guidance] Done: pouring water. Next: take one pill from the pill bottle. The pill bottle is on your left.
- 15.9 s [guidance] Done: taking the pill. Next: swallow the pill with some water. The cup is on your right.
- 20.3 s [descriptive] You are drinking from the cup.
- 22.3 s [guidance] Medicine taken. Well done.

*forgot_pill* (ground-truth step ends: pour_water 7.9 s, drink 15.7 s; repeated texts: 0)

- 0.0 s [guidance] Reminder: it is time for your medicine. First: pour a glass of water from the jug.
- 5.9 s [descriptive] You are pouring water into the cup.
- 9.3 s [guidance] Done: pouring water. Next: take one pill from the pill bottle. The pill bottle is on your left.
- 16.9 s [correction] It looks like you skipped: taking the pill. Please check your medicine, and ask someone for help if you are not sure.

*double_dose* (ground-truth step ends: pour_water 7.9 s, take_pill 14.9 s, take_pill 20.3 s, drink 26.7 s; repeated texts: 0)

- 0.0 s [guidance] Reminder: it is time for your medicine. First: pour a glass of water from the jug.
- 5.9 s [descriptive] You are pouring water into the cup.
- 9.3 s [guidance] Done: pouring water. Next: take one pill from the pill bottle. The pill bottle is on your left.
- 15.9 s [guidance] Done: taking the pill. Next: swallow the pill with some water. The cup is on your right.
- 20.2 s [safety] Stop: you already took your pill 4 seconds ago. Do not take a second dose.
- 25.6 s [descriptive] You are drinking from the cup.
- 27.9 s [guidance] Please check your medicine, and ask someone for help if you are not sure.

## H. Fall monitoring (SYNTHETIC skeletons)

12 scenarios x seeds [100, 101, 102, 103, 104] x [3, 10] fps = 120 runs through the live monitor (fake clock). Positive = an alarm is expected.

| alarm precision | alarm recall | TP | FP | FN | TN | mean delay vs timer | max delay | false alarms on hard negatives | duplicate escalations |
|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 1.0 | 40 | 0 | 0 | 80 | 0.37 s | 0.4 s | 0/50 | 0 |

The scenarios are scripted: these scores show that the monitor follows its specification, not real-world accuracy (see the REAL clips below).

Delay = alarm time - (fall start + configured timer; x urgent factor when a possible injury indicator is expected). It includes the time to detect the fall.

| scenario | correct outcome | alarms | expected alarm (s) | mean alarm (s) | mean delay (s) |
|---|---|---|---|---|---|
| fall_no_recovery | 10/10 | 10 | 63.0 | 63.36 | 0.36 |
| fall_recover_10s | 10/10 | 0 | - | - | - |
| fall_recover_40s | 10/10 | 0 | - | - | - |
| fall_wave_cancel | 10/10 | 0 | - | - | - |
| fall_no_movement | 10/10 | 10 | 33.0 | 33.36 | 0.36 |
| fall_clutch_chest | 10/10 | 10 | 33.0 | 33.36 | 0.36 |
| fall_out_of_frame | 10/10 | 10 | 33.0 | 33.36 | 0.36 |
| neg_sit_quick | 10/10 | 0 | - | - | - |
| neg_bend_pick_up | 10/10 | 0 | - | - | - |
| neg_slow_lie_down | 10/10 | 0 | - | - | - |
| neg_quick_stumble | 10/10 | 0 | - | - | - |
| neg_leave_upright | 10/10 | 0 | - | - | - |

Body actions (per frame, held-out seeds [100, 101, 102, 103, 104], [3, 10] fps):

| mode | frames | accuracy |
|---|---|---|
| rules | 47855 | 0.92 |
| classifier | 47855 | 0.988 |
| hybrid | 47855 | 0.986 |

Per class (hybrid): standing 0.977 (n=7345), sitting 0.996 (n=5460), walking 0.884 (n=595), lying_down 0.991 (n=32830), waving 0.908 (n=650), bending 0.865 (n=480), falling 1.0 (n=495)

**REAL labelled clips** (`data/labeled/falls/`, see docs/FALL_RECORDING_GUIDE.md):

No labelled real clips yet: no real-world fall numbers are reported.

## I. Brush-teeth routine (SYNTHETIC)

Test seeds [1000, 1001, 1002, 1003, 1004], variants normal, skip_brush.

| mode | frames | accuracy | macro-F1 |
|---|---|---|---|
| rules | 1998 | 0.688 | 0.682 |
| classifier | 1998 | 0.973 | 0.963 |
| hybrid | 1998 | 0.957 | 0.942 |

| variant | sessions | GT steps | step detection | median abs delay (s) | false completions | skipped step detected | runs with a false issue |
|---|---|---|---|---|---|---|---|
| normal | 5 | 15 | 1.000 | 1.2 | 0 | n/a | 0 |
| skip_brush | 5 | 10 | 1.000 | 1.27 | 0 | 1.000 | 0 |

Simulated brushing lasts a few seconds (the routine asks for two minutes; duration is not checked).

## J. Frame-rate robustness (SYNTHETIC)

Fall alarm time (s, from the start of the scripted session) at different camera frame rates:

| scenario | expected | 2 fps | 3 fps | 5 fps | 10 fps | 15 fps | 30 fps |
|---|---|---|---|---|---|---|---|
| fall_no_recovery | 63.0 | 63.0 | 63.33 | 63.4 | 63.4 | 63.33 | 63.43 |
| fall_no_movement | 33.0 | 33.0 | 33.33 | 33.4 | 33.4 | 33.33 | 33.43 |
| fall_clutch_chest | 33.0 | 33.0 | 33.33 | 33.4 | 33.4 | 33.33 | 33.43 |

Live task lane (scaled windows, real-time stamps), sessions with every step and the expected issue detected (seeds [0, 1, 2]):

| sample | 3 fps | 5 fps | 8 fps | 5 fps set, 4 reached | 5 fps set, 3 reached |
|---|---|---|---|---|---|
| tea_normal | 2/3 | 3/3 | 3/3 | 3/3 | 1/3 |
| tea_skip_step | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| tea_out_of_order | 1/3 | 3/3 | 3/3 | 3/3 | 2/3 |
| tea_rushed | 1/3 | 3/3 | 3/3 | 3/3 | 1/3 |
| tea_no_sugar | 1/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| medicine_normal | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| medicine_forgot_pill | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| medicine_double_dose | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| brush_normal | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| brush_skip_brush | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |

## K. Live pipeline frame rate (REAL models on the development laptop, CPU)

Source data/samples/tea_normal.mp4 (read at real-time pace, looped), 8 logical cores, measured 2026-12-11 20:58 by scripts/live_merge_benchmark.py. Not a controlled benchmark: other programs (editor, browser) were running.

| phase | fall-lane fps | fall ms/frame | task-lane fps | task ms/frame | CPU % (all cores) | memory MB |
|---|---|---|---|---|---|---|
| fall lane only | 7.9 | 112 | 0.0 | - | 65.8 | 520.5 |
| fall lane + make_tea | 4.4 | 234 | 3.7 | 293 | 66.4 | 682.7 |

## L. Live task-lane settings (SYNTHETIC)

Sessions with every step and the expected issue detected (seeds [0, 1, 2]). The simulation only withholds detections and hand landmarks between the intervals; it does not model detector errors.

| setting | tea | medicine | brush teeth |
|---|---|---|---|
| 5 fps, detect every frame (0.2 s) | 15/15 | 9/9 | 6/6 |
| 5 fps, detect 0.4 s | 12/15 | 9/9 | 6/6 |
| 5 fps, detect 0.8 s | 8/15 | 9/9 | 5/6 |
| 5 fps, detect 0.2 s, hands 0.4 s | 11/15 | 9/9 | 6/6 |
| 5 fps set, 4 reached, detect 0.2 s | 15/15 | 9/9 | 6/6 |
| 5 fps set, 2.5 reached (CPU cap), detect 0.2 s | 1/15 | 9/9 | 6/6 |
| 3 fps, detect every frame (0.33 s) | 8/15 | 9/9 | 6/6 |
| 3 fps, detect 0.8 s | 4/15 | 0/9 | 4/6 |
| 2 fps, detect every frame (0.5 s) | 5/15 | 9/9 | 6/6 |

## Camera run (REAL camera, scripts/stability_test.py --minutes 5 --routine make_tea, 2026-12-11 20:58-21:04)

One person in view, nobody falling. Fall lane and task lane (Make tea) on the same frames.

| FPS mean | FPS min | CPU mean (% of all cores) | memory first -> last (MB) | growth (MB) |
|---|---|---|---|---|
| 4.56 | 3.59 | 73.8 | 667.6 -> 680.1 | 12.5 |

Task routine on the same frames: make_tea; task-lane fps mean 1.22.
