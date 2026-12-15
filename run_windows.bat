@echo off
REM ======================================================================
REM  Runs the whole pipeline on Windows (Anaconda Prompt) and checks the
REM  results against the archived results and the numbers of the paper.
REM
REM    run_windows.bat            everything (several hours: RF 5 seeds + deep learning)
REM    run_windows.bat fast       LR, fixed-hyperparameter RF and reports (about 1 hour)
REM
REM  Data folder: set PMSG_DATA before starting; otherwise the dataset is
REM  looked for in ..\MitDev-Eletrica\PMSG-3phase-Dataset and ..\..\MitDev-Eletrica\...
REM  Everything is also written to run_log.txt.
REM ======================================================================
setlocal
cd /d "%~dp0"
REM look for the dataset one and two folders up
if "%PMSG_DATA%"=="" (
    for %%I in ("%~dp0..") do if exist "%%~fI\MitDev-Eletrica\PMSG-3phase-Dataset\HEALTHY_S1200_T52.mat" set PMSG_DATA=%%~fI\MitDev-Eletrica\PMSG-3phase-Dataset
)
if "%PMSG_DATA%"=="" (
    for %%I in ("%~dp0..\..") do if exist "%%~fI\MitDev-Eletrica\PMSG-3phase-Dataset\HEALTHY_S1200_T52.mat" set PMSG_DATA=%%~fI\MitDev-Eletrica\PMSG-3phase-Dataset
)
if not exist "%PMSG_DATA%\HEALTHY_S1200_T52.mat" (
    echo ERROR: data not found in "%PMSG_DATA%"
    echo Set the folder first, for example:
    echo     set PMSG_DATA=D:\data\MitDev-Eletrica\PMSG-3phase-Dataset
    goto :fail
)
python -c "import numpy, scipy, pandas, sklearn, joblib, yaml, matplotlib" 2>nul
if errorlevel 1 (
    echo ERROR: packages missing. Run:  pip install -r requirements.txt
    goto :fail
)
set FAST=
if /i "%1"=="fast" set FAST=--fast
echo Data: %PMSG_DATA%
echo Output: %~dp0results, tables, figures   (log: run_log.txt)
python -u run.py --stage all %FAST% --data "%PMSG_DATA%" --jobs %NUMBER_OF_PROCESSORS% --log run_log.txt
if errorlevel 3 goto :partial
if errorlevel 2 goto :differences
if errorlevel 1 goto :fail
echo.
echo DONE. Verification PASSED: every result checked, nothing differs. Details: VERIFICATION_REPORT.md
pause
exit /b 0
:partial
echo.
echo DONE. Verification PARTIAL: nothing differs, but not every analysis was run
echo (expected with "fast"). Details: VERIFICATION_REPORT.md
pause
exit /b 0
:differences
echo.
echo FINISHED, but the verification found differences. Open VERIFICATION_REPORT.md
echo (lines marked DIFFERENT or MISMATCH) and send it.
pause
exit /b 2
:fail
echo.
echo Stopped. Send the last lines of run_log.txt.
pause
exit /b 1
