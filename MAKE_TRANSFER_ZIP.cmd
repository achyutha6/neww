@echo off
rem Makes ..\hbu-assistive-transfer.zip: a clean copy of this project for another laptop
rem (no .env, no local settings, no personal records), with the packages and Python runtime
rem for an offline first start. On the other laptop: unzip and double-click START_HBU.cmd.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo This PC has no .venv: run START_HBU.cmd once first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" scripts\make_transfer_zip.py %*
echo.
pause
