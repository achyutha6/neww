# Privacy and consent

## What HBU does with the camera

- Everything runs **on this PC**. No video leaves the PC; nothing is sent to a cloud service.
- **No video is recorded.** Frames are analysed in memory and dropped. The task assistant uses the
  same camera frames and keeps nothing either (only its checklist and messages, in memory).
- Analysing an uploaded video (Video analysis tab) writes an annotated copy to a temporary
  folder on this PC; delete it when done.
- At an **alarm**, one annotated **snapshot** is saved in
  `%LOCALAPPDATA%\HBU\app\outputs\alerts\snapshots`. It never leaves the PC.
- An **alert log** (time, state, how long down, observed signs; no images, no addresses) is
  kept in `outputs\alerts\alerts.jsonl`.
- **Activity records** (History tab): one small file per day in `outputs\records`
  (`activity_YYYY-MM-DD.json`) with minutes per activity (sitting, walking, using a phone, ...),
  minutes per hour, and the reminders and notes given. No images, no names, no addresses. They
  are written only while the live camera monitors. Such records still say a lot about a person's
  daily life: include them when you ask for consent.
- The optional vision-language check runs **offline** by default (a built-in mock). Only if someone
  deliberately changes `tasks.vlm_backends` in configs\safety.yaml and adds an `ANTHROPIC_API_KEY`
  would small keyframes be sent to Anthropic's service; the installer never does.
- HBU needs **no internet**: it sends no email and uses no cloud service (unless someone
  deliberately switches on the vision-language service described above).

## Consent (required)

- The monitored person must **agree** to being watched by a camera, after being told what
  it does, what is saved and who can see it. If they cannot decide for themselves,
  follow the legal rules of your country for decisions on their behalf.
- **Everyone else** who may be filmed (family, carers, visitors) must be told, for example
  with a visible notice near the camera, and should be able to ask for the camera to be
  switched off during their visit.
- Bathrooms and bedrooms: only with explicit consent; consider whether the benefit
  justifies it.

## Deleting data

- Delete snapshots and the alert log at any time from `outputs\alerts`, and activity records from
  `outputs\records` (delete the files you no longer want; the History tab then shows less).
  To stop keeping records, set `behaviour: enabled: false` in configs\safety.local.yaml.
- Uninstalling asks whether to delete logs, alert history and settings.

Depending on your country (e.g. GDPR in the EU/UK), using a camera in someone's home can
make you responsible for this personal data; this guide is not legal advice.
