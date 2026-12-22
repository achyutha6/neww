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

- **Left:** the camera picture with your skeleton, a label such as `#1 MONITORING | sitting`, and
  labelled boxes around the objects in view (a cup, a phone, a book, a pen, keys...; at most 12, the
  clearest first). Hold a small object still for a few seconds: the extra-object detector looks every
  4 seconds. If part of your body is out of view it says so (for example "partly visible: legs not
  visible") instead of guessing your posture. Under the picture a sentence describes what HBU sees
  around the person, nearest first ("You are sitting. Around you: a phone in your hand, a cup on the
  table and a chair.") and small chips list those objects.
- **Right:** the fall panel. While all is well it is small; during a fall check, a warning, an alarm
  or while the buzzer sounds it becomes large with a very large **I AM OK** button. Below it: the
  Behaviour card, **Find my things** and the event log.
- If the laptop is busy, the object boxes pause by themselves ("Object boxes paused: keeping the fall
  monitor fast"): the fall monitor always comes first.

## Find my things

Press **Where are my keys?** (or wallet, phone). HBU says where it last saw the object, for example
"Your keys are on the table, next to the wallet.", but only when it saw that clearly in the last
5 minutes; otherwise it says "I can't find your keys." When it recognises that someone is searching
(reaching, walking about and looking around), it says the places it knows by itself. Phone and keys
work; "wallet" is not in the detectors' lists, so it answers "I can't find your wallet." for now.

## Photo and video analysis

On the **Photo and video** tab you can analyse one photo (people with numbers, skeleton, posture,
objects, where things are, a short description) or a recorded video (activities, prompts, a summary
paragraph with the activity flow, for example "cutting → mixing → cooking"). Photos and videos are
analysed on this PC; photos are not saved, videos only as a text record.

## Spoken or written help

The setting `assist.output` chooses how help is given: `both` (spoken and on screen, default),
`speech` or `text`. Spoken help is never played during a fall check, a warning or an alarm.

## Routines (Make tea, Brush teeth, Take medicine)

The routine assistant is switched off in the app (it stays in the program and can be switched back on
by the installer of the system: `tasks.routines_in_app`). The continuous live analysis of hands and
activities is also off by default, because on a laptop like the test laptop it slowed the fall
monitor (`tasks.analysis`).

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
