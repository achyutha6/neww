# HBU Fall Monitor: quick start

HBU watches one room through a webcam. If someone falls and does not get up, it asks "Are you
OK?", warns, then sounds an alarm on this PC (siren, voice, red screen); it does not contact
anyone outside the room. On the same camera, its task
assistant can guide you step by step through **Make tea**, **Brush teeth** and **Take medicine**.
It works without the internet.

**It is an assistive aid, not a medical device.** It can miss falls and can raise false
alarms. Read LIMITATIONS and PRIVACY_AND_CONSENT before use.

## You need

- A Windows 10 or 11 PC (64-bit), 8 GB RAM recommended, 3 GB free disk space.
- A USB or built-in webcam that sees the whole room (see CAMERA_PLACEMENT).
- Speakers that are switched on and not muted.

## Install (about 5 minutes, no administrator rights, no internet)

1. Double-click **HBU_Setup.exe**.
2. Windows may show **"Windows protected your PC"** (SmartScreen), because the installer is
   not code-signed. Click **More info**, check that the file name is HBU_Setup.exe, then
   click **Run anyway**. If your antivirus asks, allow it for this file.
   Only do this for a file you received directly from your installer/supplier; compare its
   SHA-256 with SHA256SUMS.txt if you were given one.
3. A black window shows the progress. When it is done the browser opens at
   http://localhost:8000/app/.

No HBU_Setup.exe? Unzip **HBU_Portable.zip** anywhere (for example `C:\HBU`) and
double-click **Start HBU Monitor.bat**. The first start sets up in that folder.

## First start: the setup wizard (Setup tab)

1. **Camera**: press "Find cameras and show the preview", pick the camera, stand where you
   usually are and check "Whole body visible". Lie down on the floor in view if you can do
   so safely, and check again. Press "Use this camera".
2. **Speakers**: play the test sound; you must clearly hear the siren and the voice.
3. **Person and timers**: the person's name, the room, and the times after a fall:
   check-in 10 s, warning 30 s, alarm 60 s (defaults).
4. **Check**: run the system check (about 30 s), choose whether HBU starts when you log in
   to Windows (default: off), then **Finish and start monitoring**.

## Every day

- Start: the **HBU Fall Monitor** icon on the Desktop (or Start menu). Stop: Start menu >
  HBU Fall Monitor > **Stop HBU Monitor**.
- The Live monitor tab shows the camera, the state, any countdown and the task checklist.
- To be guided through a routine: choose Make tea, Brush teeth or Take medicine and press **Start routine**.
- To cancel an alarm: press **I am OK**, or press **Space** on the dashboard,
  or **raise both arms above your head for 2 seconds**.

More: USER_GUIDE, TROUBLESHOOTING, ACCEPTANCE_TEST.
