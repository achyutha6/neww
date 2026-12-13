@echo off
rem HBU Fall Monitor: starts the monitor and opens http://localhost:8000/app/ in the browser.
rem Portable copy: the first start sets up Python packages in this folder (offline, a few minutes).
setlocal
set "HBU=%~dp0"
if not exist "%HBU%venv\Scripts\pythonw.exe" (
  if exist "%HBU%installer\install.ps1" (
    echo First start: setting up HBU in this folder. This takes a few minutes and needs no internet.
    powershell -NoProfile -ExecutionPolicy Bypass -File "%HBU%installer\install.ps1" -Portable -NoLaunch -Silent
    if errorlevel 1 (
      echo Setup failed: see the logs folder in "%HBU%".
      pause
      exit /b 1
    )
  ) else (
    echo HBU is not installed correctly: run HBU_Setup.exe again.
    pause
    exit /b 1
  )
)
cd /d "%HBU%app"
start "" "%HBU%venv\Scripts\pythonw.exe" -m hbu.app.launcher
