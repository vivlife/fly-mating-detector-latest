@echo off
REM Fine-tune from UPDATED.pt and from WITHOUT.pt on the merged dataset, compare all runs,
REM then replay ov7 through the whole program with each model and with the old one as a
REM baseline. Roughly an hour unattended.
REM
REM Double-click it. To keep a transcript too, run it as:
REM     RUN_EVERYTHING.cmd > run_log.txt 2>&1
REM
REM Nothing is overwritten: ultralytics auto-increments a run name that already exists, and
REM validate_model.py writes one summary per --tag.

setlocal enabledelayedexpansion

REM torch and numpy each ship libiomp5md.dll and loading both aborts with OMP: Error #15.
REM setlocal keeps this to this window; pytorch_env itself is not modified.
set KMP_DUPLICATE_LIB_OK=TRUE

set DL=C:\Users\crick\Downloads
set DATA=%DL%\mating_merged_v2_all\data.yaml
set PROJECT=%DL%\mating_train_v1
set VIDEOS=%DL%\HARVEST_BLIND_GAPS_for_PC\videos
set UPDATED=%DL%\UPDATED.pt
set WITHOUT=%DL%\WITHOUT.pt

cd /d "%~dp0"
call conda activate pytorch_env
if errorlevel 1 goto failed

echo.
echo ============ checking inputs ============
for %%F in ("%DATA%" "%UPDATED%" "%WITHOUT%") do (
    if not exist %%F (
        echo MISSING: %%F
        goto failed
    )
    echo   ok  %%F
)
if not exist "%VIDEOS%" (
    echo MISSING: %VIDEOS%
    goto failed
)
echo   ok  %VIDEOS%

REM A relative "path: ." in data.yaml resolves against the working directory, not the yaml's
REM folder, so training from here would look for images under this scripts folder. Rewrite it
REM to an absolute path if the merge wrote the relative form.
findstr /b /c:"path: ." "%DATA%" >nul 2>&1
if not errorlevel 1 (
    echo   fixing relative path in data.yaml
    powershell -Command "(Get-Content '%DATA%') -replace '^path: .*', 'path: %DL:\=/%/mating_merged_v2_all' | Set-Content '%DATA%'"
)

echo.
echo ============ 1/6  fine-tune from UPDATED.pt ============
yolo detect train model="%UPDATED%" data="%DATA%" epochs=150 patience=30 imgsz=640 batch=16 seed=42 device=0 project="%PROJECT%" name=finetune_updated
if not exist "%PROJECT%\finetune_updated\weights\best.pt" goto failed

echo.
echo ============ 2/6  fine-tune from WITHOUT.pt ============
yolo detect train model="%WITHOUT%" data="%DATA%" epochs=150 patience=30 imgsz=640 batch=16 seed=42 device=0 project="%PROJECT%" name=finetune_without
if not exist "%PROJECT%\finetune_without\weights\best.pt" goto failed

echo.
echo ============ 3/6  every run at its own best epoch ============
python compare_runs.py "%PROJECT%"

echo.
echo ============ 4/6  ov7 replay, OLD model (baseline) ============
python validate_model.py --model "%WITHOUT%" --session ov7 --videos "%VIDEOS%" --tag baseline

echo.
echo ============ 5/6  ov7 replay, fine-tuned from UPDATED ============
python validate_model.py --weights "%PROJECT%\finetune_updated\weights\best.pt" --session ov7 --videos "%VIDEOS%" --tag ft_updated

echo.
echo ============ 6/6  ov7 replay, fine-tuned from WITHOUT ============
python validate_model.py --weights "%PROJECT%\finetune_without\weights\best.pt" --session ov7 --videos "%VIDEOS%" --tag ft_without

echo.
echo ================================================================
echo Done.
echo Reports:        %~dp0validation\ov7_v1_*.txt
echo.
echo Read the ov7 tables first, at the row for true mating 5. With the old model it says
echo   2 (2 valid) 5,6 ^| SPLIT into 2 counted matings ... buzz at 15:45
echo A retrained model that fixed the blind spot says 1 (1 valid) and ok, with no buzz,
echo because true mating 5 is odd and this session vibrates on even matings.
echo.
echo The step 4 baseline exists to prove the replay reproduces the live run. If it does not
echo reproduce the SPLIT, the offline config does not match the Jetson and steps 5 and 6
echo cannot be trusted either.
echo.
echo In step 3, watch recall over mAP50: recall is how often the pair is found at all, which
echo is the failure that splits a mating. WITHOUT.pt scored 0.9158 on this same val split.
pause
exit /b 0

:failed
echo.
echo A step failed above. Nothing after it ran.
pause
exit /b 1
