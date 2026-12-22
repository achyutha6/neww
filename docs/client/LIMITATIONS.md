# Limitations

**HBU is an assistive aid, not a medical device.** It does not replace personal care, an
emergency call button, or a professional alarm service.

## Fall monitor

- **It can miss falls**: outside the camera view, in the dark, behind furniture, falls straight
  towards the camera, very slow slides to the floor (they look like lying down on purpose), or when
  the PC is off, asleep or overloaded.
- **It can raise false alarms**: lying on the floor on purpose quickly (exercise, playing with a
  child or a pet), dropping onto a low sofa, unusual camera angles.
- It **needs the whole body in view** and must **see the person standing first** after it starts
  (to learn their height).
- It analyses a flat (2-D) picture of body keypoints; several people at once, mirrors and posters
  can confuse it.
- Possible injury signs (no movement, a hand held to the chest, ...) are observations that shorten
  the countdown, **never a diagnosis**.
- **HBU alerts only the room it is in**: siren, voice and red screen on this PC. Nobody outside is
  contacted (there is no email or phone alert); someone must be able to hear the siren. The siren
  depends on the speakers being on and loud.

## Task assistant (Make tea, Brush teeth, Take medicine)

- The hand-object and task layers were **validated mainly on simulated (SYNTHETIC) sessions**:
  scripted scenes with simulated perception. Their accuracy with a real camera in a real kitchen or
  bathroom has **not** been measured.
- **Objects:** the object detector knows standard everyday classes such as *cup*, *bottle*,
  *spoon*, *bowl* and *toothbrush*. A **kettle, a tea caddy, a jug, a pill bottle or a tablet are
  not standard detector classes**: the system uses look-alike classes (a kettle is often seen as a
  "bottle" or "vase", a pill bottle as a "bottle") and asks the optional vision-language check to
  confirm them. A water bottle can therefore be taken for the kettle or the pill bottle, and a
  single pill (tablet) is too small to be detected at all: taking a pill is recognised from the
  hand movement (a pinching hand at the mouth), not from seeing the pill.
- **What the camera needs** for the task assistant: the **hands and the objects visible** (not
  hidden behind the body or a cupboard door), the objects on a table or counter in view, **good,
  even light**, and the person not too far away (hands at least as big as a few centimetres on the
  screen). The camera position that is best for the fall monitor (high, whole room) is often too
  far for small objects: a second, closer camera position may be needed, but **only one camera is
  used at a time**.
- **Speed.** Brush teeth and Take medicine run at 2 frames per second; that is enough in
  simulation and leaves the CPU to the fall monitor. Make tea needs 5 frames per second, because
  stirring is quick. On the development laptop (4 cores, no GPU) tea reached only about 3
  frames/s next to the fall monitor; in simulation **the stirring step can then be missed**
  (docs/EVALUATION.md, L). With the smaller detector input (`tasks.imgsz: 320`) it reached about
  4 frames/s, but how well a real spoon is detected at that size is untested. A faster PC
  (or a GPU) is the reliable fix. Step messages can come a few seconds late.
- The fall monitor is never paused or slowed on purpose for a routine; if it drops below 4
  frames/s, the task assistant skips frames instead.
- Brushing for two minutes is not timed: the brushing step is "done" once brushing was seen.
- Spoken guidance is paused during any fall check-in or alarm (the fall alarm always has priority).

## Behaviour monitor (activities in context, reminders, inactivity, history)

- **Phone, computer and book** are found by a general object detector every 3 seconds. A phone
  hidden in the hand, a small or dark laptop, or poor light can be missed; a remote control can be
  taken for a phone. Real-room accuracy has **not** been measured: the logic was tested on
  scripted timelines (SYNTHETIC), and the detector only on the project's drawn sample frames (no
  phone, laptop or book in them).
- "Working at a computer" means "a laptop / keyboard / mouse within reach of the hands"; HBU cannot
  tell work from games or films.
- **Inactivity** means "no visible movement": someone reading or watching TV very calmly, or
  dozing, can trigger the check; someone out of view cannot. It is not a fall detector (that is the
  fall monitor's job) and not a health monitor.
- Reminders and "less active than usual" are simple rules on the person's own records, not
  medical advice. The comparison needs at least 3 previous days monitored for a similar time.
- Activity time is counted only while the person is in view and the camera monitors; gaps and
  other people in view make the totals less accurate (the largest person is followed).

## Results

- All accuracy figures are from **SYNTHETIC** (simulated) data. Real-world performance has not
  been measured; test it in your home with the ACCEPTANCE_TEST checklist.
- The default timers (10/30/60 s) are a compromise between fast help and false alarms; shorter
  timers give more false alarms.

## Added in December 2026 (objects, relations, finding things, photos, food preparation)

- **Objects:** two detectors work together. The standard one knows 80 everyday object types (cup, phone,
  book, laptop, scissors...); it has no "pen", "key" or "pan". The extra-object detector (YOLOE, included)
  knows about 4,600 names, including pen, pencil, key, glasses, watch, remote, pan, pot and cutting board,
  but not "wallet". It is slower, so it looks every 4 seconds: hold an object still for a few seconds,
  in good light, not too far from the camera. Small, thin or partly hidden things (a pen in a fist) can
  still be missed or named loosely (for example "pencil" for a pen). On the test webcam no phone or cup
  was detected in three earlier runs; the reason is not known (light, distance or angle are likely).
- **Where things are:** worked out from the picture only (no depth): "on the table" can really be "in
  front of the table". Unsure places are not said; HBU says "I can't find ..." instead.
- **Searching and food preparation (cutting, mixing, cooking):** the rules are proposals awaiting your
  approval and were checked only on simulated scenes, not on real people or real kitchens.
- **Reaching:** checked on simulated skeletons only.
- **Speed:** on a slow laptop the object boxes and descriptions pause to keep the fall monitor fast.
  The speed profiles "balanced" and "high" need a faster computer and were not measured.
- **Photos:** the posture in a photo is a still-image estimate; movements (walking, falling) cannot be
  seen in a photo and are not claimed.
