@echo off
rem Stops the HBU API + UI started by run_local.bat.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop_local.ps1" %*
timeout /t 3 >nul
