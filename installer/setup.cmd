@echo off
rem HBU_Setup.exe runs this after unpacking. Arguments are passed on to install.ps1
rem (e.g. HBU_Setup.exe /Q /C:"cmd.exe /c .\setup.cmd -Silent -InstallDir C:\Test\HBU").
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0bootstrap.ps1" %*
exit /b %errorlevel%
