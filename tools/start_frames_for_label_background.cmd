@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_frames_for_label_background.ps1"
exit /b %ERRORLEVEL%
