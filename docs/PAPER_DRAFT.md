# Human Behaviour Understanding for Intelligent Assistive Systems: Context-Aware Activity and Interaction Analysis with Adaptive Prompting

*Draft. Every number comes from `python scripts/evaluate.py` (run of 2026-12-11 21:05,
`docs/EVALUATION.md`). All quantitative results are on synthetic data. References marked
**[VERIFY]** are placeholders the authors must find and check; no citation here has been
verified.*

## Abstract

Assistive systems must understand what a person is doing with the objects around them
before they can help. We present a vision framework that detects and tracks people, hands
and objects, analyses hand-object interactions, motion and timing, recognises activities
with a hybrid rule/classifier model, and queries a vision-language model (VLM) with
scene-specific prompts generated from the recognised entities and task context. The output
is turned into text, speech and visual guidance. We use tea making as the driving task: a
five-step routine with an optional step, where the system tracks progress, detects skipped
and out-of-order steps, gives object-location hints and raises safety alerts. On simulated
tea-making sessions with simulated perception, the system reaches 0.904 per-frame activity
accuracy (macro-F1 0.910) on held-out sessions, detects every ground-truth step (115 of 115)
with no false completions, and flags every skipped or out-of-order step. Event-triggered
VLM querying uses 20.2 calls per minute against 45.0 for a 1 Hz baseline. A second routine,
taking medicine, reaches 0.935 per-frame accuracy, detects every step, and flags a forgotten
pill and a second dose in every simulated session; a third, brushing teeth, reaches 0.957 and flags a
skipped brushing step in every session. On the same camera, a fall monitor based on body
keypoints escalates from a check-in to a local alarm (siren, voice, red screen) when a person
does not get up, shortening the countdown when possible injury indicators are observed; on 120
runs of scripted skeleton scenarios it raised every expected alarm and no false alarm on 50
hard-negative runs. Results on real video, with a real VLM and on real (safely staged) falls are
not yet available.

## 1. Introduction

- Motivation: everyday-task assistance for older adults and people with cognitive
  impairments **[VERIFY: cite surveys on assistive technology / ambient assisted living]**.
- Gap: activity recognisers output labels, not *context*. Generic VLM captioning is slow,
  expensive and unaware of the task state.
- Contributions:
  1. An interpretable interaction pipeline (HOI scoring with grasp-point fit and motion
     coupling, hysteresis tracking) feeding a hybrid activity recogniser with evidence strings.
  2. **Adaptive prompt generation**: entity selection, prioritised structured facts,
     situation-dependent templates (safety, task-step check, object guidance, verification) and
     a token budget.
  3. A task state machine with transfer evidence (spoon: container → cup), out-of-order and
     missed-step handling, and a non-repeating multimodal feedback manager.
  4. A tea-making simulator that produces labelled sessions with deviations (skipped,
     out-of-order, optional, rushed) and exercises the full pipeline without models.

## 2. Related work

- Human-object interaction detection **[VERIFY: e.g. HOI detection benchmarks and methods]**.
- Egocentric and kitchen activity recognition datasets **[VERIFY: kitchen/egocentric datasets]**.
- Hand pose estimation **[VERIFY: MediaPipe Hands paper]**; detection and tracking
  **[VERIFY: YOLO family; ByteTrack]**.
- VLMs for video understanding and prompting **[VERIFY: VLM surveys; SmolVLM technical report]**.
- Task guidance and step tracking in assistive cooking **[VERIFY]**.

## 3. Method

**3.1 Perception.** YOLOv8n with ByteTrack (or YOLO-World for open-vocabulary classes),
mapped to canonical objects through an editable vocabulary (*bottle → kettle*). A track
manager keeps history, velocity and ghost tracks through occlusion. MediaPipe gives
21-point hands, labelled open, fist, pinch or point from finger-extension ratios.

**3.2 Interaction.** For each hand-object pair, a holding score is a weighted sum of fingertip
contact, grasp-point fit (pinch midpoint or curled fingertips inside the box), grasp pose,
box overlap and motion coupling (cosine and speed ratio of hand and object velocity). Each
hand holds at most one object. Object-specific cues upgrade *holding* to *using* (kettle above
cup, spoon in cup, cup near face). Relations start and end with hysteresis
(3 / 4 frames) and an EMA confidence.

**3.3 Activity.** Windows of 20 frames (stride 5) yield a fixed feature vector: relation
fractions per object, object-pair proximity/above/inside, hand speed, energy, stillness,
autocorrelation periodicity, circularity, held-object rise/drop and hold start/end events.
A YAML rule engine scores each activity with human-readable evidence, and a RandomForest
gives probabilities. Fusion is 0.5 / 0.5; minimum-duration smoothing needs a label to win
2 windows, and labels are attributed to window centres.

**3.4 Adaptive prompting.** At a trigger (interaction change, activity change, low confidence,
refresh, 3 s cooldown), 1–2 sharp, mutually different keyframes are sent with a prompt built
from: hands and their relations with durations, *relevant* objects only (current, recent,
nearby, needed by the next step), proxy objects flagged for confirmation, the hypothesis with
evidence, motion, the task step and recent events. A template is chosen by situation, e.g.
*"The user is making tea and is on step 3 (Add sugar or milk). Hand holds a spoon near the cup.
Is the user adding sugar or milk or stirring?"*. The answer is constrained to JSON. Agreement
raises confidence, and disagreement is recorded as evidence. VLM-confirmed names relabel
proxy objects and can choose between ambiguous steps (tea vs sugar).

**3.5 Assistance.** The tea routine is YAML. Activity evidence completes a step when the activity
segment ends; transfer evidence completes one step per transfer. A step completed before
pending required steps marks them missed (*out_of_order* issue, or *missed* if terminal); a
missed step done later becomes *done_late*. Feedback has priorities (safety > correction >
guidance > descriptive), a 4 s cooldown with preemption, 20 s de-duplication, and text, speech
(pyttsx3 → gTTS → silent) and overlay output.

**3.6 Fall monitoring.** YOLOv8n-pose gives COCO-17 body keypoints with track ids. Per person, time-based features (torso angle, drop of the body centre and its speed in body heights per second, stillness) drive a state machine: a fast drop to the floor is a possible fall, confirmed after 2 s; a check-in follows at 10 s, a pre-alarm at 30 s and an alarm at 60 s after the fall (configurable). Possible injury indicators that are observed (no movement, a hand held to the head, chest or hip, crawling, repeated failed attempts to rise, no reaction to the check-in) halve the timers; the text never claims a diagnosis. Recovery (3 s stably upright) and a cancel (button, key, or both arms raised for 2 s) end an episode; a person who leaves the view after a fall keeps the countdown running. The alarm sounds a siren and a spoken warning, shows a red screen and writes one escalation per incident, reminders and a resolved entry to a local alert log with one annotated snapshot.

**3.7 One camera, two lanes.** The fall lane processes every frame it can and hands the newest frame, with its keypoints, to a task lane in its own thread that runs Sections 3.1-3.5 at a fixed nominal rate; every frame-count setting is scaled to that rate. The task lane pauses during any fall episode and backs off when the fall lane slows, and its speech is played only while no fall episode is active, so task feedback never delays or mutes a fall warning.

## 4. Experiments

**Setup.** The simulator scripts tea sessions (about 33–41 s at 15 fps) with randomised layout,
timing and stirring radius, rendered at 640×480. Perception is replayed from ground truth with
noise (1.5 px box jitter, 1 px landmark jitter, 2 % dropped detections). Training uses 200
sessions (seeds 0–19 × 5 tea, 3 medicine and 2 brush-teeth variants); testing uses 25 tea,
15 medicine and 10 brush-teeth sessions (seeds 1000–1004). Hardware: CPU-only
Windows laptop.

**Activity recognition (synthetic, per frame, 13,098 frames).**

| mode | accuracy | macro-F1 |
|---|---|---|
| rules | 0.631 | 0.643 |
| classifier | 0.927 | 0.932 |
| hybrid | 0.904 | 0.910 |
| hybrid without centre alignment | 0.722 | 0.732 |

**Task tracking (synthetic, 25 sessions, 115 ground-truth steps).** Every step was detected
(detection rate 1.000 in all five variants), with no false completions and no false issues.
The skipped stirring step (skip_step) and the tea-before-water order (out_of_order) were
detected in 5/5 sessions each. Median absolute timing offset relative to the scenario's
step end: 1.2 s.

**Feedback (synthetic, developer-annotated).** On the fully annotated normal session, recall is
0.667 and precision 0.667 (6 non-descriptive messages, 6 expected). Recall is 1.000 on rushed
(including the hot-kettle alert) and 0.667 on skip_step and out_of_order. No forbidden
messages and no repeated texts occurred in any session. Section 5 explains the misses.

**Efficiency (CPU).** VLM calls per minute: event-triggered 20.17 vs 45.0 for a fixed 1 Hz
policy (−55 %). Full pipeline with simulated perception: 33.41 FPS in the reported run. Real
perception (YOLOv8n + ByteTrack + MediaPipe) on a 640-px photo: 180 ms mean per frame (p95 199 ms).
Repeated runs on the same machine varied about 2× with background load.

**Adaptive vs static prompts.** Adaptive prompts averaged 407 approximate tokens against 125 for
the static baseline. **Answer accuracy was not measured**: no real VLM backend was available
when the results were produced.

**Take-medicine routine (synthetic, 15 sessions, 5,424 frames, reported separately).** Pour water,
take one pill, drink. The pill bottle and jug are COCO proxies (bottle, vase), mapped by the
routine's label overrides. Per-frame accuracy: rules 0.674, classifier 0.937, hybrid 0.935
(macro-F1 0.937; `taking_pill` F1 0.950). Every ground-truth step was detected (40 of 40) with no
false completions and no false issues. A forgotten pill was reported as missed in 5/5 sessions,
and a second pill raised the safety alert in 5/5, 1.6–1.9 s after the second pill reached the
mouth.

**Brush-teeth routine (synthetic, 10 sessions, 1,998 frames).** Pick up the toothbrush (a COCO
class), brush, put it back. Per-frame accuracy: rules 0.688, classifier 0.973, hybrid 0.957. Every
step was detected (25 of 25) with no false completions; the skipped brushing step was reported in
5/5 sessions. The simulated brushing lasts seconds; duration is not checked.

**Fall monitoring (synthetic skeletons).** Twelve scripted scenarios (seven falls, five hard
negatives: sitting down quickly, bending, lying down slowly, a stumble, leaving upright) × 5 seeds ×
3 and 10 frames/s = 120 runs through the live monitor with a fake clock. Alarm precision and recall
1.0 (40 TP, 0 FP, 0 FN, 80 TN), no false alarm on the 50 hard-negative runs, one escalation per
incident; the alarm came 0.37 s (mean) after the configured timer, i.e. the time needed to detect
the fall. The alarm time varied by at most 0.43 s between 2 and 30 frames/s. Body actions: per-frame
accuracy 0.920 (rules), 0.988 (classifier), 0.986 (hybrid). These scenarios are scripted: they show
that the monitor follows its specification, not its real-world detection rate.

**Live system on one camera (real models, development laptop, not a controlled benchmark).** On a
looped video, the fall lane ran at 7.9 frames/s alone and 4.4 frames/s with the tea routine, whose
lane reached 3.7 frames/s. In a 5-minute webcam run with both lanes the fall lane averaged 4.56
frames/s (minimum 3.59; memory +12.5 MB) and the task lane only 1.22 frames/s, because it backs off
whenever the fall lane is below 4 frames/s. In simulation the tea routine needs about 4–5 frames/s
in that lane (section J of docs/EVALUATION.md); medicine and brush teeth were correct at every
tested rate.

## 5. Discussion

- Centre alignment explains most of the gap between window-level classifier CV (0.983) and
  per-frame accuracy. The remaining errors sit at activity boundaries (pick-up vs scoop;
  the first second of stirring, before periodicity builds up).
- The rule engine alone is weak (0.631) but supplies evidence strings used in prompts and
  explanations. Untuned 50/50 fusion is slightly worse than, or equal to, the classifier alone on synthetic data.
- Completing a step when its activity ends, rather than when the activity is first
  recognised, was necessary for correct guidance timing ("Done: pouring water" while still pouring).
- Feedback misses come from sub-second disagreements between when a spoon transfer is confirmed
  and the annotated step end, and from a finish message merged into a correction.

## 6. Limitations

All quantitative results are synthetic, with idealised perception. No real tea-making clips and no
real VLM were evaluated, and the feedback annotation is the developer's own, not a user study.
Geometry is 2-D. Kettles and tea containers rely on COCO proxies until a VLM confirms them.
Efficiency depends strongly on machine load. The pill step is recognised from an empty
hand at the mouth, which other gestures can mimic, and the double-dose alert comes only after the
second pill reaches the mouth. Fall results come from scripted skeletons; no real or safely staged
fall recordings were evaluated. On the development laptop the live task lane runs too slowly for
reliable tea guidance next to the fall monitor, which always has priority. The system is an
assistive aid, not a medical device.

## 7. Conclusion and future work

The framework links interaction analysis, activity recognition, task-state reasoning and adaptive VLM
prompting into context-aware guidance, demonstrated on tea making, taking medicine and brushing teeth,
and combines it with fall monitoring and caregiver alerting on one camera. Next steps: record and annotate
5–10 real sessions (`docs/RECORDING_GUIDE.md`); run the adaptive vs static ablation with a real VLM;
tune fusion with cross-validation on training data; run the user study (`docs/user_study_template.md`).

## References

To be compiled and verified by the authors (all **[VERIFY]** items above).
