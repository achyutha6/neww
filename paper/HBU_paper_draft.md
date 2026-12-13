# AI-Based Human Behaviour Understanding for Intelligent Assistive Systems Using a Single Camera and a CPU-Only Computer

*Author Name, Supervisor Name (placeholders)*

**Abstract**: 
Intelligent assistive systems must do more than recognise isolated actions: they need to
understand what a person is doing, with which objects, for how long, and whether the situation
is unusual or unsafe. This paper presents a human behaviour understanding (HBU) system that
analyses a live camera stream on a single CPU-only computer. It detects people and objects,
estimates body and hand keypoints, infers human–object interactions (near, touching, holding,
using), recognises daily activities and body postures (walking, sitting, standing, lying down,
using a phone, working at a computer, reading and routine-specific activities), and analyses
behaviour over time: interaction sequences in daily-living routines, sitting and inactivity
durations, and changes in daily activity levels. From this understanding the system detects
concerning situations (possible falls, prolonged inactivity, skipped or repeated routine steps,
reduced activity) and generates context-aware prompts, reminders and alerts. A user interface
shows the live view, detections, activities, interactions, behaviour analysis, prompts, alerts
and the activity history; records keep labels and durations only, never images. Safety alerts
have strict priority over all other output. Because no annotated real recordings were
available, accuracy was measured on simulated sessions: per-frame activity accuracy of 0.904 to
0.957 across three routines and 0.986 for body actions, detection of all 180 ground-truth
routine steps and every injected deviation, and fall-alarm precision and recall of 1.0 with no
false alarm on 50 hard negatives. On an Intel Core i5-8350U the safety pipeline runs at
8.6–9.1 frames/s alone and 4.9–7.7 frames/s with routine analysis. Real-world accuracy remains
to be measured.

**Keywords**: 
human behaviour understanding, assistive systems, human–object interaction, activity
recognition, temporal behaviour analysis, fall detection, smart prompt generation, pose
estimation, ambient assisted living

## Introduction

Assistive technology for older adults, people with cognitive impairments and people who live
alone is moving from single-purpose devices towards systems that understand behaviour in
context [1]. Understanding behaviour means more than labelling a frame: the
system must know who is present, which objects they handle, which activity they perform, how
long it lasts, in which order steps follow each other, and how today compares with previous
days. Such understanding allows timely, meaningful assistance: an alarm after a fall
[2], guidance through activities of daily living (ADL) [3], or a
reminder to stand up after long sitting [4].

Deploying behaviour understanding in a home raises practical constraints that benchmark
research often leaves aside. The system must run continuously on commodity hardware without
a GPU, react within seconds, keep safety-critical alerts independent of convenience functions,
explain itself in plain language and respect privacy. This paper presents a complete HBU
system built around these constraints and evaluates it, keeping simulated and real
measurements strictly apart.

The contributions are:

- a layered HBU pipeline that goes from perception (people, objects, body and hand
keypoints) through human–object interactions and activity recognition to temporal behaviour
analysis, on one camera and one CPU;
- detection of concerning situations at three time scales: seconds (possible falls with
escalation and observed injury indicators), minutes (prolonged sitting and inactivity,
deviations from routine step sequences) and days (reduced activity against the person's own
history);
- smart prompt generation that turns behavioural context into prioritised, de-duplicated
reminders, guidance and alerts, with an optional event-triggered vision–language check;
- an architecture in which safety alerts can never be delayed, replaced or muted by other
outputs, with privacy-preserving activity records and an accessible interface;
- an evaluation on simulated sessions and real CPU measurements that quantifies how the
achievable frame rate limits fine-grained behaviour analysis.

## Literature Survey

*Detection, tracking and pose.* Single-stage detectors made real-time object detection
practical [5]; this work uses YOLOv8 [6] trained on COCO
[7], with ByteTrack association [8]. Multi-person 2D pose
estimation [9] provides skeletons for body-level reasoning, and MediaPipe
[10], [11] provides 21 hand landmarks per hand on
a CPU.

*Activity and interaction understanding.* Video action recognition progressed from
two-stream networks [12] to 3D convolutional models
[13], and skeleton-based recognition models joints as spatio-temporal graphs
[14]. Human–object interaction (HOI) detection localises a person, an object and
their relation [15], [16]. Household and kitchen datasets such
as MPII Cooking [17], EPIC-KITCHENS [18] and Charades
[19] show the variety of fine-grained daily activities. These models are
usually trained on large labelled datasets and evaluated offline, often with a GPU, and they
recognise actions rather than behaviour over time.

*Fall and inactivity monitoring.* Surveys group fall detectors into wearable, ambient and
vision-based systems and point to the gap between laboratory accuracy and real use, including
false alarms and privacy concerns [20], [1]. Depth and
accelerometer fusion has been used on embedded platforms [21].

*Assistive prompting and language models.* The COACH system showed that automated
prompting can help older adults with dementia complete a daily task with fewer caregiver
interventions [22]. Vision–language models (VLMs) such as Flamingo
[23] and compact models such as SmolVLM [24] can
describe scenes and answer questions about them, which makes them candidates for verifying
ambiguous situations and for generating natural prompts.

*Gap.* Few systems combine interaction-level activity understanding, temporal behaviour
analysis at several time scales, concerning-situation detection and context-aware prompting on
one camera and one CPU, while guaranteeing that safety alerts have priority. This work targets
that combination with interpretable components that need no training data from the end user.

## Problem Statement

Given a single RGB stream $I_t$ with real timestamps $t$, captured at a variable rate of a few
frames per second, the system must continuously and on a CPU:
(i) detect the people and relevant objects in view and estimate body and hand keypoints;
(ii) infer human–object interactions and recognise the current activity and posture of each
person;
(iii) analyse behaviour over time: the progress of a daily-living routine through its steps,
the duration of sitting, computer use, phone use and stillness, and the daily activity level
compared with previous days;
(iv) detect concerning situations, namely a possible fall followed by no recovery (escalating
within configured times $T_c < T_w < T_a$: check-in, warning, alarm; 10, 30 and 60 s by
default, halved when an injury indicator is observed), prolonged inactivity, deviations from a
routine (skipped, out-of-order or repeated steps) and reduced activity;
(v) generate context-aware prompts, reminders and alerts; and
(vi) display the analysis and keep activity records and event history.
Constraints: (a) no prompt or reminder may delay, replace or mute a safety alert; (b) all
timers use real time, never frame counts; (c) no video is recorded and no data leaves the
computer; (d) the system is an assistive aid, not a medical device.

## Proposed Methodology

The methodology follows the levels of behaviour understanding: perception, interactions,
activities, temporal behaviour, concerning situations and prompts.

### Perception: People, Objects and Keypoints
YOLOv8n-pose (COCO-17 keypoints, 416-pixel input) detects people and their body keypoints on
every processed frame. For interaction analysis, YOLOv8n with ByteTrack detects and tracks
people and objects, and MediaPipe estimates hand landmarks; body keypoints are reused by
matching person boxes (intersection over union $\geq 0.3$), so the pose model runs once per
frame. Objects that are not COCO classes (e.g. a kettle or a pill bottle) are mapped from
look-alike classes and can optionally be confirmed by a VLM. A separate low-rate scan
(YOLOv8n at 320 px every 3 s) looks for objects that give context to everyday behaviour: a
phone, a laptop, keyboard or mouse, and a book.

### Human–Object Interactions
For each hand and object track, the normalised fingertip-to-box distance, the hand–box overlap
and the correlation of hand and object velocities yield one of *near*, *touching*,
*holding* or *using*. Hysteresis (3 frames to start, 4 to end) and exponential
smoothing of confidences suppress flicker. Interaction events (start, end, change of relation)
form the interaction sequence used by the higher levels.

### Activity and Posture Recognition
*Body postures and actions.* Time-based pose features (torso angle, drop of the body
centre and its speed, keypoint motion, thigh orientation, wrist height and oscillation, in body
heights per second) are classified into standing, sitting, walking, lying down, bending,
waving and falling by rules fused with a random forest and smoothed over a short window.

*Interaction-level activities.* Features computed over sliding windows of 20 frames
(stride 5) at the 15 frames/s design rate (interaction states, hand speeds and periodicity,
object motion and hand–face proximity) are recognised by a rule engine that encodes each
activity's evidence (e.g. *stirring*: holding a spoon over a cup with periodic hand
motion) and a random forest [25] (150 trees, depth 12, scikit-learn
[26]) trained on 18,115 simulated windows. The hybrid score for
activity $a$ is

$$s_a = w r_a + (1-w) p_a, \qquad w = 0.5,$$

where $r_a$ is the rule score and $p_a$ the classifier probability; a window is *idle* if
$\max_a s_a < 0.35$, a new label must persist for two windows, and labels are attributed to
the window centre to remove half-window lag.

*Activities in context.* If a phone, a computer device or a book from the context scan
lies within 0.25 body heights of a wrist (for a phone, also the face), a sitting or standing
person is labelled *using a phone*, *working at a computer* or *reading*.

### Temporal Behaviour Analysis
*Routine sequences.* Daily-living routines are described declaratively as steps with
evidence (activities, objects), optional steps and safety rules. Three routines were
implemented as examples of ADL: beverage preparation (making tea: pour, add tea, add sugar or
milk, stir, drink), medication intake (pour water, take one pill, drink) and oral hygiene
(take the toothbrush, brush, put it back). A state machine marks steps *done*,
*done late* (out of order) or *missed*, and detects repeated steps such as a second
dose.

*Durations.* Stillness is measured robustly to back-and-forth motion as

$$v(t) = \frac{1}{h (t-t_0)} \max_{s \in [t_0, t)} \max_{j} \lVert \mathbf{p}_j(t) - \mathbf{p}_j(s) \rVert ,$$

where $\mathbf{p}_j$ are keypoints, $h$ is the body height and $[t_0, t)$ a 2 s window; the person
is still if $v < 0.08$. Continuous episodes of sitting (ended by a 60 s break), computer and
phone use (2 min gaps tolerated) and stillness are tracked in real time.

*Daily patterns.* Daily records store seconds per activity and active and monitored
seconds per hour (labels and durations only).

### Detection of Concerning Situations
*Possible falls.* A drop of at least 0.30 body heights within 1.5 s at $\geq 0.6$ body
heights/s gives POSSIBLE FALL; if the person is not upright again after 2 s (torso
$\geq 55^{\circ}$ from vertical and body centre $\geq 0.35$ body heights low mean "on the
floor"), the state becomes CONFIRMED DOWN, and the episode escalates to
CHECK-IN, PRE-ALARM and ALARM at $T_c, T_w, T_a$ measured from the
fall (Fig. 2). Observed injury indicators (no movement for 8 s, a wrist held to the
head, chest or hip for 3 s, crawling, two failed attempts to rise, no reaction) multiply the
times by 0.5; they are reported as observations, never as a diagnosis. Standing upright for
3 s, a button, a key or raising both arms for 2 s ends the episode.

*Prolonged inactivity.* A visible person who stays still for 30 min is asked "Are you
OK?"; if there is still no movement 2 min later, a note is raised on the dashboard.

*Routine deviations.* Skipped, out-of-order and repeated steps and unsafe handling (a hot
kettle moved too fast) are reported with corrective or safety prompts.

*Behaviour change.* From noon, a note "less active than usual" is raised if

$$\frac{A_{\text{today}}}{M_{\text{today}}} < \rho \cdot \frac{1}{|D|}\sum_{d \in D} \frac{A_d}{M_d}, \qquad \rho = 0.5,$$

where $A$ and $M$ are active and monitored seconds up to the current hour and $D$ contains at
least three previous days with comparable monitored time.

### Smart Prompt Generation
All outputs pass through prompt generators that use the behavioural context. Routine guidance,
corrections and safety warnings are ranked by priority (safety $>$ correction $>$ guidance $>$
descriptive), de-duplicated, rate-limited and subject to cooldowns. Behaviour reminders are
generated after 45 min of sitting, 50 min at a computer and 30 min on a phone; their wording
includes the activity, the duration and the time of day (e.g. "it is getting late" after
21:00) and changes when repeated; they are repeated only after 20 min and suppressed at night,
during a routine and during any fall episode. An optional VLM check is called only on events
(low activity confidence, unexpected objects, step changes) with an adaptive prompt template
(step check, object guidance, activity verification, description); by default it runs as an
offline mock.

## System Architecture

Fig. 1 shows the architecture. Only the capture thread reads the camera and keeps
the newest frame. The fall lane processes it first and then hands the frame to the task lane
through a one-frame slot, so a slow task lane only drops task frames. The task lane pauses
entirely during any fall episode, siren or test alarm, backs off when the fall lane falls
below 4 frames/s, and uses a separate speech queue whose audio is played only if no fall
episode is active. The behaviour layer is updated after the fall logic, outside its lock.

Because the task pipeline counts frames, it runs at a nominal rate $f$ and every frame-count
parameter $n$ designed for 15 frames/s (activity windows, periodicity lags, tracker history,
interaction hysteresis) is rescaled as

$$n' = \max\!\left(n_{\min}, \operatorname{round}\!\left(n \cdot f / 15\right)\right).$$

The rate is capped per routine: 5 frames/s for beverage preparation (stirring at 1–2 strokes/s
needs it) and 2 frames/s for medication intake and oral hygiene, which leaves more CPU to the fall lane (Section VIII).

*Fig.: System architecture. One camera feeds a fall lane (red, priority), a behaviour layer
and a task lane. The task lane reuses the fall lane's keypoints, pauses and stays silent
during any fall check, and backs off when the fall lane slows down. The API and dashboard
show the camera with skeleton, states, checklists, prompts and history.*

(Diagram drawn in LaTeX/TikZ; see the compiled PDF.)

*Fig.: Fall state machine. Times are measured from the fall ($T_c, T_w, T_a$ = 10, 30, 60 s
by default, halved after an observed injury indicator). Dashed arrows: the episode ends.*

(Diagram drawn in LaTeX/TikZ; see the compiled PDF.)

## Implementation

The system is written in Python 3.12 (about 150 source, script and test files) with PyTorch 2.15 (CPU),
Ultralytics 8.4, MediaPipe 1.3, OpenCV 5.1 and scikit-learn 1.9. A FastAPI service on the
local loopback interface exposes the monitor, the routines and the behaviour records; a
Streamlit dashboard (Figs. 3 and 4) shows the camera with skeleton
and labels, a large state card with an "I AM OK" button during an alarm, chips for body
action, activity and hand action, the routine checklist, a behaviour card, an event log and a
history chart. A first-run wizard selects the camera (with a whole-body check), tests the
speakers, sets names and timers and runs a system check that measures the pose model speed
and picks a safe input size. A launcher restarts crashed services (watchdog). Every external
model sits behind an interface with an offline implementation, all settings are in YAML
files, and the system installs per user, offline, from a self-extracting Windows installer.

Privacy measures: no video is recorded; frames are processed in memory; only one annotated
snapshot is kept per alarm; activity records contain labels and durations only and are
written only while a live camera is monitored; nothing is sent over the network. The alarm is
deliberately local (siren, voice, screen), so the deployment must ensure that someone can
hear it. The code base contains 294 fast unit and integration tests and 3 tests with the real
models.

![](ieee/figures/ui_monitoring.png)
![](ieee/figures/ui_alarm.png)

*Fig.: Client dashboard rendered by the real user interface against a stub API with a
simulated stick-figure camera image (illustrative status values, not measurements). (a)
State card, body and hand chips, routine checklist with the next instruction, and behaviour
card with a sitting reminder. (b) Alarm state with a large "I AM OK" button.*

![](ieee/figures/ui_history.png)

*Fig.: History tab: minutes per activity per day as a stacked chart with the same numbers
in a table (illustrative stub records, not measurements).*

## Experimental Setup

*Data.* No annotated recordings of real people performing the routines or falling
were available, and nobody was asked to fall. Accuracy was therefore measured on a scripted
scene simulator that produces per-frame ground truth (activity, step, object boxes, hand
landmarks, skeletons) and drives the pipeline with simulated perception and observation noise.
Training used seeds 0–19; tests used held-out seeds 1000–1004 for routines and 100–104 for
falls. Routine variants: beverage preparation (normal, skipped step, out of order, no sugar,
rushed), medication intake (normal, forgotten pill, double dose) and oral hygiene (normal,
skipped brushing). Twelve fall
scenarios (falls with and without recovery, no movement, a hand on the chest, leaving the view;
hard negatives such as sitting down quickly, bending, lying down slowly and stumbling) were
run at 3 and 10 frames/s.

*Metrics.* Per-frame activity accuracy and macro-F1; step detection rate, false
completions and issue detection for routines; alarm precision, recall and delay relative to
the configured timer for falls; task-lane correctness (every step and the expected issue
detected) under different live settings; frame rate, CPU and memory for real-time operation.

*Hardware.* All real measurements used one laptop: Intel Core i5-8350U (4 cores,
8 threads, 1.7 GHz), 16 GB RAM, integrated graphics, no CUDA GPU, Windows 11. Real-time runs
read a sample video at real-time pace or the built-in webcam; other programs were running, so
the figures are indicative, not a controlled benchmark.

## Results and Discussion

### Activity Recognition
Table I and Fig. 5 summarise per-frame accuracy. The classifier
and the hybrid clearly outperform the rules alone; the hybrid keeps the rule engine's
interpretable evidence at a cost of 0.2–2.3 points of accuracy against the classifier alone. Most beverage-preparation errors are
stirring frames labelled as adding an ingredient and idle frames labelled as placing an object
(Fig. 6), both at activity boundaries. Fig. 7 shows a
recognised timeline against the ground truth.

**TABLE: Per-frame Activity Recognition on Held-Out Simulated Sessions (SYNTHETIC)**

| lrcccc@{}}

Activity domain | Frames | Metric | Rules | Classifier | Hybrid |
|–-|–-|–-|–-|–-|–-|
| Beverage prep. | 13{,098} | Acc. | 0.631 | 0.927 | 0.904 |
|  |  | Macro-F1 | 0.643 | 0.932 | 0.910 |
| Medication | 5{,424} | Acc. | 0.674 | 0.937 | 0.935 |
|  |  | Macro-F1 | 0.707 | 0.940 | 0.937 |
| Oral hygiene | 1{,998} | Acc. | 0.688 | 0.973 | 0.957 |
|  |  | Macro-F1 | 0.682 | 0.963 | 0.942 |
| Body actions | 47,855 | Acc. | 0.920 | 0.988 | 0.986 |

*Fig.: Per-frame accuracy by recogniser (SYNTHETIC held-out sessions; values from
Table I).*

(Chart drawn in LaTeX; data: legend Rules, Classifier, Hybrid; (Beverage,0.631) (Medication,0.674) (Oral hygiene,0.688) (Body actions,0.920) / (Beverage,0.927) (Medication,0.937) (Oral hygiene,0.973) (Body actions,0.988) / (Beverage,0.904) (Medication,0.935) (Oral hygiene,0.957) (Body actions,0.986))

![](ieee/figures/confusion_hybrid.png)

*Fig.: Confusion matrix of the hybrid interaction-level activity recogniser on simulated
beverage-preparation (tea) sessions (frames).*

![](ieee/figures/timeline_example.png)

*Fig.: Ground-truth and recognised (hybrid) activity timeline of one simulated beverage-preparation (tea) session
(seed 1000); dotted lines mark the ground-truth step ends.*

### Temporal Behaviour Analysis, Prompts and Fall Alarms
Table II lists routine tracking and fall alarm results. All 180 ground-truth steps
over the three routines were detected without false completions (median absolute delay
1.2–1.27 s), and every injected deviation (skipped and out-of-order beverage-preparation steps, a forgotten pill, a
double dose, skipped brushing) was reported; the double-dose alert came 1.6–1.87 s after the
second pill reached the mouth. Against hand-annotated expectations for four beverage-preparation sessions,
feedback recall ranged from 0.667 to 1.0 with no forbidden message and no repeated sentence.
Event-triggered VLM calls ran at
20.17 per minute against 45 for a fixed 1 Hz baseline. The answer accuracy of a real VLM was not
measured because only the offline mock was used.

The fall alarm reached precision and recall of 1.0 over 120 runs (40 true positives, 80 true
negatives), raised no alarm in 50 hard-negative runs and never escalated twice for one
incident. The mean delay relative to the configured timer was 0.37 s (maximum 0.4 s), which is
the time needed to detect the drop. The alarm time stayed within 0.43 s of the expected time
from 2 to 30 frames/s (Fig. 8), because all timers use real time. Body actions
reached 0.986 per-frame accuracy (hybrid). Since the scenarios are scripted, these numbers show
that the monitor follows its specification, not its real-world accuracy.

**TABLE: Routine Sequence Analysis and Fall Alarm Results (SYNTHETIC)**

| lcccc@{}}

Routine | Sessions | GT steps | Step detection | Deviations detected |
|–-|–-|–-|–-|–-|
| Beverage prep. | 25 | 115 | 1.000 | 10/10 |
| Medication | 15 | 40 | 1.000 | 10/10 |
| Oral hygiene | 10 | 25 | 1.000 | 5/5 |
| \multicolumn{5}{@{}l}{Fall alarm (12 scenarios $\times$ 5 seeds $\times$ \{3, 10\} frames/s = 120 runs)} |
| \multicolumn{5}{@{}l}{\quad Precision 1.0, recall 1.0 (TP 40, FP 0, FN 0, TN 80)} |
| \multicolumn{5}{@{}l}{\quad Hard-negative false alarms 0/50; mean / max delay 0.37 / 0.40 s} |

*Fig.: Fall alarm delay versus camera frame rate (SYNTHETIC; identical for the no-recovery,
no-movement and hand-on-chest scenarios).*

(Chart drawn in LaTeX; data: legend alarm time $-$ expected time; (2,0.00) (3,0.33) (5,0.40) (10,0.40) (15,0.33) (30,0.43))

### Real-Time Operation and Analysis Rate
Table III and Fig. 9 report real measurements. Alone, the fall lane
processed 8.6–9.1 frames/s. Analysing beverage preparation (nominal 5 frames/s, 416-px detector)
lowered it to 4.9 frames/s while the task lane reached only 2.9 frames/s; with a 320-px detector
input the fall lane stayed at 7.7 frames/s and the task lane reached 4.05 frames/s. Medication intake at
its 2 frames/s cap left the fall lane at 7.7 frames/s. In a 5-minute webcam run with beverage-preparation
analysis, the fall lane averaged 4.56 frames/s (minimum 3.59), CPU use was 73.8% of all cores
and memory grew by 12.5 MB. The behaviour object scan took about 33 ms every 3 s and did not
measurably lower the fall-lane rate (8.7 frames/s).

Table IV shows why these rates matter. In simulation, beverage-preparation tracking was fully
correct when the lane was configured for 5 frames/s and reached at least 4, but failed in most
sessions when only 2.5 of 5 frames/s were reached, and also when objects were detected only
every 0.4 s or hands every 0.4 s (the moving spoon and the stirring rhythm are lost). Medication
intake and oral hygiene stayed correct at 2 frames/s. The practical lessons are to lower the
*nominal* rate per routine (the windows are rescaled to it) rather than drop frames below
it, and to detect objects on every lane frame. On the test laptop, live beverage-preparation guidance is
therefore not reliable without the smaller detector input or a faster computer, whereas the
fall alarm keeps running at 4.5 frames/s or more, where its timing is unaffected.

**TABLE: Real-Time Measurements on an Intel Core i5-8350U (REAL Models, CPU; First Three Rows on a Sample Video at Real-Time Pace)**

| lcccc@{}}

Routine (task-lane rate, detector input) | Fall lane fps | Task fps | Task ms |
|–-|–-|–-|–-|
|  | alone | + task |  |  |
| Beverage prep. (5 fps, 416 px) | 8.62 | 4.87 | 2.90 | 275 |
| Beverage prep. (5 fps, 320 px) | 8.85 | 7.70 | 4.05 | 202 |
| Medication (2 fps, 416 px) | 9.07 | 7.70 | 1.85 | 231 |
| Webcam 5 min, beverage prep. (5 fps, 416 px) | – | 4.56 | 1.22 | – |

*Fig.: Measured frame rates on the test laptop (REAL models; the same sample video read at
real-time pace for all three runs). Nominal analysis rates: 5 frames/s for beverage preparation,
2 for medication intake.*

(Chart drawn in LaTeX; data: legend Safety lane alone, Safety lane + routine analysis, Routine analysis; (Beverage 416 px,8.62) (Beverage 320 px,8.85) (Medication 416 px,9.07) / (Beverage 416 px,4.87) (Beverage 320 px,7.70) (Medication 416 px,7.70) / (Beverage 416 px,2.90) (Beverage 320 px,4.05) (Medication 416 px,1.85))

**TABLE: Task-Lane Settings: Sessions with Every Step and the Expected Issue Detected (SYNTHETIC, Seeds 0–2)**

| lccc@{}}

Setting | Beverage | Medication | Oral hyg. |
|–-|–-|–-|–-|
| 5 fps, detect every frame | 15/15 | 9/9 | 6/6 |
| 5 fps, detect every 0.4 s | 12/15 | 9/9 | 6/6 |
| 5 fps, detect every 0.8 s | 8/15 | 9/9 | 5/6 |
| 5 fps, hands every 0.4 s | 11/15 | 9/9 | 6/6 |
| 5 fps set, 4 reached | 15/15 | 9/9 | 6/6 |
| 5 fps set, 2.5 reached | 1/15 | 9/9 | 6/6 |
| 3 fps, detect every frame | 8/15 | 9/9 | 6/6 |
| 2 fps, detect every frame | 5/15 | 9/9 | 6/6 |

### Limitations
All accuracy figures come from simulated sessions with simulated perception; they do not
include detector errors on real images, real hand occlusions or real falls. Kettles and pill
bottles are not COCO classes; real detection of phones, laptops and books in the behaviour layer
was not measured; the real VLM was not evaluated; the system was tested on one laptop and one
webcam; no user study has been carried out. Inactivity is "no visible movement" and can be
triggered by calm reading or dozing. The alarm is local and alerts only people within hearing.

## Conclusion

This paper presented a single-camera, CPU-only human behaviour understanding system for
assistive use. It moves from perception through human–object interactions and activity
recognition to temporal behaviour analysis, detects concerning situations at the scale of
seconds (falls), minutes (inactivity, routine deviations) and days (reduced activity), and turns
this understanding into prioritised prompts and alerts, with privacy-preserving records and an
accessible interface. On simulated sessions, the
system detected every routine step and injected issue and raised fall alarms with perfect
precision and recall and sub-second delay relative to its timers; real measurements on a
mid-range laptop showed that the fall lane stays above 4.5 frames/s while a routine runs. The
evaluation also showed that fine-grained interaction sequences such as beverage preparation
need about 5 frames/s of analysis, which motivated per-routine rate caps and a priority design in which guidance,
not safety, absorbs the CPU shortage.

## Future Scope

Future work includes recording consented, annotated real sessions of the three routines and
safely staged falls (with mats and a spotter) to measure real-world accuracy; fine-tuning the
detector for kettles, pill bottles and toothbrushes; a user study with older adults and
caregivers; evaluating real VLM backends for ambiguous situations; optional remote
notification through a secure channel chosen by the user; GPU or neural-accelerator
deployment for higher task-lane rates; multi-camera coverage; and learned models of personal
routines for earlier detection of behaviour change.

## Acknowledgment

The authors used an AI assistant to help implement the software and draft this manuscript;
all design decisions, results and text were reviewed by the authors, and every reported number
was produced by the project's evaluation scripts.

## References


[1] Igual, Raul and Medrano, Carlos and Plaza, Inmaculada, "Challenges, issues and trends in fall detection systems", BioMedical Engineering OnLine, vol. 12, pp. 66.

[2] World Health Organization, "Falls", Fact sheet, 2021.

[3] Katz, Sidney and Ford, Amasa B. and Moskowitz, Roland W. and Jackson, Beverly A. and Jaffe, Marjorie W., "Studies of illness in the aged. The index of ADL: A standardized measure of biological and psychosocial function", JAMA, vol. 185, pp. 914--919.

[4] Bull, Fiona C. and Al-Ansari, Salih S. and Biddle, Stuart and others, "World Health Organization 2020 guidelines on physical activity and sedentary behaviour", British Journal of Sports Medicine, vol. 54, pp. 1451--1462.

[5] Redmon, Joseph and Divvala, Santosh and Girshick, Ross and Farhadi, Ali, "You only look once: Unified, real-time object detection", Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), pp. 779--788.

[6] Jocher, Glenn and Chaurasia, Ayush and Qiu, Jing, "Ultralytics YOLOv8", Software, AGPL-3.0 license, 2023.

[7] Lin, Tsung-Yi and Maire, Michael and Belongie, Serge and Hays, James and Perona, Pietro and Ramanan, Deva and Dollar, Piotr and Zitnick, C. Lawrence, "Microsoft COCO: Common objects in context", Proc. European Conf. Computer Vision (ECCV), pp. 740--755.

[8] Zhang, Yifu and Sun, Peize and Jiang, Yi and Yu, Dongdong and Weng, Fucheng and Yuan, Zehuan and Luo, Ping and Liu, Wenyu and Wang, Xinggang, "ByteTrack: Multi-object tracking by associating every detection box", Proc. European Conf. Computer Vision (ECCV).

[9] Cao, Zhe and Hidalgo, Gines and Simon, Tomas and Wei, Shih-En and Sheikh, Yaser, "OpenPose: Realtime multi-person 2D pose estimation using part affinity fields", IEEE Trans. Pattern Analysis and Machine Intelligence, vol. 43, pp. 172--186.

[10] Lugaresi, Camillo and Tang, Jiuqiang and Nash, Hadon and others, "MediaPipe: A framework for building perception pipelines", arXiv:1906.08172.

[11] Zhang, Fan and Bazarevsky, Valentin and Vakunov, Andrey and Tkachenka, Andrei and Sung, George and Chang, Chuo-Ling and Grundmann, Matthias, "MediaPipe Hands: On-device real-time hand tracking", arXiv:2006.10214.

[12] Simonyan, Karen and Zisserman, Andrew, "Two-stream convolutional networks for action recognition in videos", Advances in Neural Information Processing Systems (NeurIPS), pp. 568--576.

[13] Carreira, Joao and Zisserman, Andrew, "Quo vadis, action recognition? A new model and the Kinetics dataset", Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), pp. 6299--6308.

[14] Yan, Sijie and Xiong, Yuanjun and Lin, Dahua, "Spatial temporal graph convolutional networks for skeleton-based action recognition", Proc. AAAI Conf. Artificial Intelligence.

[15] Chao, Yu-Wei and Liu, Yunfan and Liu, Xieyang and Zeng, Huayi and Deng, Jia, "Learning to detect human-object interactions", Proc. IEEE Winter Conf. Applications of Computer Vision (WACV), pp. 381--389.

[16] Gkioxari, Georgia and Girshick, Ross and Dollar, Piotr and He, Kaiming, "Detecting and recognizing human-object interactions", Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), pp. 8359--8367.

[17] Rohrbach, Marcus and Amin, Sikandar and Andriluka, Mykhaylo and Schiele, Bernt, "A database for fine grained activity detection of cooking activities", Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), pp. 1194--1201.

[18] Damen, Dima and Doughty, Hazel and Farinella, Giovanni Maria and Fidler, Sanja and Furnari, Antonino and Kazakos, Evangelos and Moltisanti, Davide and Munro, Jonathan and Perrett, Toby and Price, Will and Wray, Michael, "Scaling egocentric vision: The EPIC-KITCHENS dataset", Proc. European Conf. Computer Vision (ECCV), pp. 720--736.

[19] Sigurdsson, Gunnar A. and Varol, Gul and Wang, Xiaolong and Farhadi, Ali and Laptev, Ivan and Gupta, Abhinav, "Hollywood in homes: Crowdsourcing data collection for activity understanding", Proc. European Conf. Computer Vision (ECCV).

[20] Mubashir, Muhammad and Shao, Ling and Seed, Luke, "A survey on fall detection: Principles and approaches", Neurocomputing, vol. 100, pp. 144--152.

[21] Kwolek, Bogdan and Kepski, Michal, "Human fall detection on embedded platform using depth maps and wireless accelerometer", Computer Methods and Programs in Biomedicine, vol. 117, pp. 489--501.

[22] Mihailidis, Alex and Boger, Jennifer N. and Craig, Tammy and Hoey, Jesse, "The COACH prompting system to assist older adults with dementia through handwashing: An efficacy study", BMC Geriatrics, vol. 8, pp. 28.

[23] Alayrac, Jean-Baptiste and Donahue, Jeff and Luc, Pauline and others, "Flamingo: A visual language model for few-shot learning", Advances in Neural Information Processing Systems (NeurIPS).

[24] Marafioti, Andres and others, "SmolVLM: Redefining small and efficient multimodal models", arXiv:2504.05299.

[25] Breiman, Leo, "Random forests", Machine Learning, vol. 45, pp. 5--32.

[26] Pedregosa, Fabian and Varoquaux, Gael and Gramfort, Alexandre and others, "Scikit-learn: Machine learning in Python", Journal of Machine Learning Research, vol. 12, pp. 2825--2830.
