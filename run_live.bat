@echo off
rem Live fall monitor: webcam 0 (DirectShow), alarm on this computer (siren, voice, screen).
rem Extra arguments are passed on, e.g.  run_live.bat --source clip.mp4 --time-scale 10
rem Assistive aid, not a medical device: it can miss falls or raise false alarms,
rem needs the whole body in view, and needs the consent of anyone filmed.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo The virtual environment is missing: run run_local.bat once first.
  exit /b 1
)
.venv\Scripts\python.exe scripts\live_monitor.py %*
