@echo off
setlocal

REM ---------------------------------------------------------------------------------------------------
REM Offline A/B for the vibration hard-lock, on the REAL mating41 clip at the REAL buzz frame.
REM
REM The m41 log (mating41_...115154_289999.log) shows mating #3 confirmed at onset frame 21669, buzzed
REM 3.0 min later -> frame 21669 + 3*60*10fps = 23469. The displaced pair then returned 7.77 FL then
REM 8.16 FL away (both past the old 6 FL reach), so the LIVE run split one mating into #3/#4/#5.
REM
REM This fires the buzz at that exact frame, forces a 15 s detector dropout right after it (the FP16
REM flicker that a clean .pt does not reproduce on its own), and runs the clip twice:
REM   RUN 1  hard lock ON  (shipped default)      -> the mating should stay ONE count.
REM   RUN 2  hard lock OFF (pre-fix behaviour)     -> the displaced return splits into a SECOND count.
REM The only thing that changes between the two runs is FLY_MATING_STIMULUS_HARD_LOCK.
REM
REM Run it from this folder in the activated pytorch_env (or via the Anaconda Prompt).
REM ---------------------------------------------------------------------------------------------------

cd /d "%~dp0"

set "ROOT=%USERPROFILE%\Downloads"
set "CLIP=%ROOT%\mating41_20260714_115154_289999.mp4"
set "MODEL=%ROOT%\UPDATED.pt"

if not exist "%CLIP%"  ( echo ERROR: missing clip  %CLIP%   & exit /b 1 )
if not exist "%MODEL%" ( echo ERROR: missing model %MODEL%  & exit /b 1 )
python -c "import cv2, torch, ultralytics" 1>nul 2>nul
if errorlevel 1 ( echo ERROR: activate pytorch_env first ^(needs cv2, torch, ultralytics^). & exit /b 1 )

REM Live protocol: single pair-box model, 10 x 500 ms pulses (offline bout = 9.5 s).
set FLY_MATING_PAIR_ONLY=1
set FLY_MATING_PULSE_MAX_MS=500
set FLY_MATING_PAUSE_MAX_MS=500
set FLY_MATING_PULSES_PER_PUNISHMENT=10

REM --max-frames 26000 covers onset 21669, buzz 23469, the live splits at 23723/23996, and the
REM re-confirm window -- about 26k frames instead of the whole ~64k clip, so each run is quick on the 5070.

echo.
echo === RUN 1/2 : hard lock ON (shipped default) ===
set FLY_MATING_STIMULUS_HARD_LOCK=1
set FLY_MATING_POST_STIMULUS_REACQUIRE_FL=20
set FLY_MATING_POST_STIMULUS_CONTINUITY_S=60
python -m mating_detector_v7.offline_runner "%CLIP%" --mating-model "%MODEL%" --pair-conf 0.35 --punish-at-frame 23469 --stimulus-dropout-frames 150 --max-frames 26000 --summary "%ROOT%\ab_mating41_LOCK_ON.json"
if errorlevel 1 exit /b 1

echo.
echo === RUN 2/2 : hard lock OFF (pre-fix behaviour) ===
set FLY_MATING_STIMULUS_HARD_LOCK=0
set FLY_MATING_POST_STIMULUS_REACQUIRE_FL=0
set FLY_MATING_POST_STIMULUS_CONTINUITY_S=0
python -m mating_detector_v7.offline_runner "%CLIP%" --mating-model "%MODEL%" --pair-conf 0.35 --punish-at-frame 23469 --stimulus-dropout-frames 150 --max-frames 26000 --summary "%ROOT%\ab_mating41_LOCK_OFF.json"
if errorlevel 1 exit /b 1

echo.
echo ============================== RESULT ==============================
python -c "import json; a=json.load(open(r'%ROOT%\ab_mating41_LOCK_ON.json')); b=json.load(open(r'%ROOT%\ab_mating41_LOCK_OFF.json')); on=a['n_confirmed_matings']; off=b['n_confirmed_matings']; print('  hard lock ON :', on, 'confirmed mating(s)'); print('  hard lock OFF:', off, 'confirmed mating(s)'); print('  --> the lock removed', off-on, 'phantom split(s) around the buzz'); print('  buzz delivery (ON):', a.get('punishments_delivered')); print('  ON summary: ab_mating41_LOCK_ON.json  |  OFF summary: ab_mating41_LOCK_OFF.json')"
echo ===================================================================
endlocal
