# Troubleshooting

Logs: `%LOCALAPPDATA%\HBU\logs` (install_*.log, launcher.log, api.log, ui.log). They never
contain passwords.

| problem | what to do |
|---|---|
| "Windows protected your PC" when installing | More info > Run anyway (see QUICK_START). |
| Antivirus blocks or deletes HBU_Setup.exe | Restore it / allow it in the antivirus, or use HBU_Portable.zip. |
| HBU_Setup.exe closes at once without installing | Wait a minute (the antivirus may still be scanning the file) and run it again; or use HBU_Portable.zip. |
| Setup failed | Read the last lines of the newest install_*.log; run HBU_Setup.exe again (it repairs). |
| The browser does not open | Open http://localhost:8000/app/ yourself. Wait 30-60 s after starting: the first start loads the pose model. |
| "The API ... is not reachable" | Start HBU Fall Monitor again; if it persists, Stop HBU Monitor, then start. |
| No camera found | Plug the webcam in; close Teams/Zoom/Camera app; Settings > Privacy & security > Camera: allow camera access and "Let desktop apps access your camera". |
| "Camera blocked or covered" | Remove the cover/sticker; turn on a light. |
| "Too dark" | More light, or a night light. |
| "Not fully visible: feet ..." | Move the camera higher or further away (CAMERA_PLACEMENT). |
| No siren / no voice | Unmute and turn up the speakers; Setup > Speakers > Play test sound. |
| PC slow / fan loud | System check sets a lower speed automatically; close other heavy programs. |
| Monitoring stopped at night | The PC went to sleep: Settings > System > Power > Sleep = Never (the system check warns about this). |
| The task assistant does not move on to the next step | Hands and objects must be visible and well lit; a kettle or pill bottle may not be recognised (see LIMITATIONS). Stop and start the routine to begin again. |
| "The task assistant runs slower than planned" | Close other programs, or set `tasks.fps` lower in configs\safety.yaml. Fall monitoring is not affected. |
| No task messages during a fall check | Expected: the fall alarm has priority; the task assistant resumes afterwards. |
| False alarm (e.g. lying on the floor to exercise) | Cancel with I am OK or both arms up. Repeated false alarms: check the camera placement. |

Repair or update: run the newer HBU_Setup.exe. Your settings, logs and
alert history are kept.
