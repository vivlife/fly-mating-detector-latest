@echo off
setlocal EnableExtensions

REM Compatibility alias for the standard Downloads layout. The dual-model
REM launcher now owns the paths, environment check, messages, and pause.
set "RUNNER=%~dp0run_dual_model_overnight_harvest.cmd"
if not exist "%RUNNER%" (
    echo ERROR: Runner not found:
    echo   %RUNNER%
    echo.
    pause
    exit /b 2
)

set "DUAL_HARVEST_PAUSE=1"
set "DUAL_HARVEST_HOLDOUTS=%~1"
call "%RUNNER%"
set "EXIT_CODE=%ERRORLEVEL%"

endlocal & exit /b %EXIT_CODE%
