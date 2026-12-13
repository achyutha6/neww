@echo off
rem Double-click launcher: starts the HBU API + UI and opens the browser.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_local.ps1" %*
if errorlevel 1 pause
