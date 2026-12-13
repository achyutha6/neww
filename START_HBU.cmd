@echo off
rem HBU Assistive Monitor: double-click to check and install what is missing (Python 3.12,
rem packages) and start the app in the browser. Keep the window open while HBU runs.
title HBU Assistive Monitor
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_hbu.ps1" %*
if errorlevel 1 (
  echo.
  echo HBU could not start. Read the message above, then press a key to close this window.
  pause >nul
)
