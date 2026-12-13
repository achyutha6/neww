# User guide

## What happens after a fall

Times are measured from the fall (defaults; change them in Setup > Person and timers).

| time | state | what you see and hear |
|---|---|---|
| 0 s | POSSIBLE FALL | a fast drop to the floor was seen |
| 2 s | CONFIRMED DOWN | still on the floor |
| 10 s | CHECK-IN | voice: "Are you OK? ..." and an orange banner |
| 30 s | PRE-ALARM | voice: "I will sound the alarm in 30 seconds ..." |
| 60 s | **ALARM** | red banner, voice and **siren on this PC**; the alarm is logged with one snapshot |

If the monitor sees a *possible injury sign* (no movement at all, a hand held to the head,
chest or hip, crawling, repeated failed attempts to get up, or no reaction to the
check-in), all times are **halved**. These are observations, never a diagnosis.

HBU does not contact anyone outside the room: someone must be able to hear the siren. While
the alarm lasts, a "still down" entry is written to the alert log every 10 minutes.

## How to cancel (at any time: check-in, warning or alarm)

- press **I am OK** on the dashboard (red button; during an alarm a very large **I AM OK** appears), or
- press **Space** on the dashboard (or **c** / **Space** in the monitor page), or
- **raise both arms above your head for about 2 seconds** (works lying on the floor too).

Getting up and standing steadily for 3 seconds also ends it ("recovered").
If the person is still on the floor 2 minutes after a cancel, the monitor checks in again.

## The dashboard (Live monitor tab)

- **Left:** the camera picture with your skeleton and a label such as `#0 MONITORING | sitting`; a
  blue chip shows what your hands are doing with an object (for example "holding cup"). Below it, the
  next spoken instruction of a running routine, and a strip with the camera state and the speed.
- **Right:** a large status card whose colour, icon and words follow the state (green MONITORING,
  blue CHECK-IN, amber POSSIBLE FALL / PRE-ALARM, red ALARM with a very large **I AM OK** button and
  the countdown, grey NO CAMERA / PAUSED); chips for your body action, hand action and fall state; the
  task card; the buttons **I am OK** and **Test alarm**; and the event log.

## The task assistant: Make tea, Brush teeth, Take medicine

Choose a routine on the dashboard (or the Routines tab) and press **Start routine**. The
assistant follows you on the same camera:

| routine | steps |
|---|---|
| Make tea | pour hot water, add tea, add sugar or milk (optional), stir, drink or serve |
| Brush teeth | pick up the toothbrush, brush, put the toothbrush back |
| Take medicine | pour a glass of water, take one pill, swallow it with water |

The checklist shows done steps with a green check, the current step in bold with a play sign,
upcoming steps in grey, optional steps marked "(optional)". It tells you what comes next ("Next:
stir the tea with the spoon"), says when a step was skipped or done out of order, warns if a hot
kettle is moved fast, and stops you if you take a **second dose** of medicine. Messages are not
repeated. During a fall check-in or an alarm the task assistant pauses and stays silent.
Press **Stop routine** when you are done.

## Behaviour card, reminders and History

The **Behaviour** card on the Live monitor tab shows how long you have been sitting, at the
computer, on the phone or without moving, today's active minutes, the latest reminder and any
note. The chips show your **Activity** (for example "using phone") next to the body position.
Reminders are spoken (not at night, not during a routine, never during a fall check). The
**History** tab shows your days as a chart and a table. Only minutes per activity are kept, never
pictures.

## Other buttons

- **Test alarm**: siren and red banner for a few seconds. Use it to check the sound.
- **Enable sound in this browser**: also plays the siren and voice in the browser (one click
  is needed because browsers block sound until you click).

## The siren

It plays until the alarm is cancelled or the person recovers, for at most 5 minutes; the
alarm (red screen) continues after the siren stops.

## Start, stop, auto-start

- Start: Desktop icon **HBU Fall Monitor**. Stop: Start menu > **Stop HBU Monitor**.
- Auto-start at login: Setup > Finish (tick or untick the box, then Finish).
- The monitor restarts itself if it crashes or if the camera was unplugged and comes back.

## Privacy

Nothing is recorded. Only one picture (snapshot) is saved at an alarm, on this PC. See PRIVACY_AND_CONSENT.
