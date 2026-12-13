# Caregiver guide

For family members and carers who set the system up for someone or look after them.

**HBU is an assistive aid, not a medical device.** It can miss falls and can raise false alarms.
It does not replace regular contact, a personal alarm button or a professional alarm service.

**HBU does not contact anyone outside the room.** The alarm is a siren and a voice on the PC and a
red screen. Someone must be able to hear it (in the same home, or a neighbour), or the person
must also have another way to call for help, such as a personal alarm button or a phone within
reach.

## What the system does

1. **Fall monitor (always on).** If the person falls and does not get up, it asks "Are you OK?"
   after 10 s, warns after 30 s and raises the **alarm after 60 s** (default timers): a **siren**
   on the PC (up to 5 minutes), a spoken message and a **red screen**. Possible injury signs (no
   movement, a hand held to the chest/head/hip, crawling, failed attempts to get up, no reaction)
   halve the times. Each alarm is written to the alert log with one snapshot picture
   (`outputs\alerts`), so you can see later what happened.
2. **Task assistant (when started).** Guides the person step by step through **Make tea**,
   **Brush teeth** or **Take medicine**, says what comes next, notices a skipped or repeated step
   (for example a second dose of medicine) and warns about a hot kettle moved too fast. It uses the
   same camera. It pauses and stays silent during any fall check: **the fall alarm always has
   priority**.

## When you hear the siren

- Go to the person **now**. Press **I am OK** (or the Space key) only when they are safe; the
  person can also cancel by raising both arms for about 2 seconds or pressing the button.
- If they are hurt or you cannot reach them, call emergency services.
- The event log on the Live monitor tab shows when the fall was seen and what signs were observed
  (observations, never a diagnosis).

## Reminders, inactivity and the History tab

- HBU gives spoken **reminders**: stand up after 45 minutes of sitting, rest your eyes after 50
  minutes at a computer, a break after 30 minutes on the phone. Not between 22:00 and 07:00, not
  during a routine, never during a fall check. They also appear in the event log.
- **Not moving for 30 minutes** while in view: HBU asks "Are you OK?". If there is still no
  movement 2 minutes later, a note appears on the dashboard.
- The **History** tab shows minutes per activity per day for 7, 14 or 30 days, with a table, the
  reminders and notes. A note "**less active than usual**" appears after midday when the person
  has been active much less than on their previous days. It is an observation, not a diagnosis:
  a cold, visitors or the camera position can explain it.
- To change the times, copy the `behaviour:` lines you want from `configs\safety.yaml` into
  `configs\safety.local.yaml` (for example `sit_break_min: 60`, or `0` to switch a reminder off),
  then restart HBU.

## Setting it up for someone

- Follow QUICK_START (installation and the four setup steps) and CAMERA_PLACEMENT.
- Check that the siren is loud enough to be heard where the carers are (press **Test alarm**).
- Discuss PRIVACY_AND_CONSENT with the person and get their agreement first.
- Run the ACCEPTANCE_TEST checklist together (safe scenarios only; never fall on purpose).
- Make sure the PC never goes to sleep (the System check warns about it) and that the speakers are on.

## Daily and weekly checks

- The dashboard shows **MONITORING** in green and "Camera ok" in the health strip.
- Once a week: press **Test alarm** (siren for a few seconds) and check that it can be heard.
- After moving the camera or furniture: Setup > Camera again.
