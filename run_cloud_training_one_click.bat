@echo off
setlocal

echo =====================================================
echo  Automate Analysis Forex - One Click Cloud Training
echo =====================================================
echo.

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Virtual environment not found.
    echo Run install_windows.bat first.
    echo.
    pause
    exit /b 1
)

if not exist ".env" (
    echo ERROR: .env not found.
    echo Run install_windows.bat first, then fill required credentials.
    echo.
    pause
    exit /b 1
)

if not exist "data" mkdir data
if not exist "models" mkdir models
if not exist "logs" mkdir logs
if not exist "history" mkdir history

echo This will:
echo   1. Read fresh broker data from your local Exness MT5
echo   2. Upload the data to GitHub Release latest-mt5-data
echo   3. Trigger GitHub cloud model training
echo   4. Wait for training to finish
echo   5. Download the trained models back to this PC
echo.
echo Keep MT5 open and logged in before continuing.
echo.

".venv\Scripts\python.exe" upload_mt5_training_data.py --wait --download-models --timeout-minutes 120
if errorlevel 1 (
    echo.
    echo FAILED: Cloud training pipeline did not complete.
    echo Check the message above for missing token, MT5 connection, or GitHub workflow error.
    echo.
    pause
    exit /b 1
)

echo.
echo =====================================================
echo  DONE: Cloud-trained models are updated locally.
echo =====================================================
echo.
pause
