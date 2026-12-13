@echo off
rem Stops HBU Fall Monitor (the API, the UI and the camera).
cd /d "%~dp0app"
"%~dp0venv\Scripts\python.exe" -m hbu.app.launcher --stop
timeout /t 3 >nul
