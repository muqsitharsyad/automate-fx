@echo off
echo =====================================================
echo  Automate Analysis Forex - Starting Server
echo =====================================================
echo.

:: Change to the directory where the batch file is located
cd /d "%~dp0"

:: Activate virtual environment
if not exist ".venv\Scripts\activate.bat" (
    echo ERROR: Virtual environment not found!
    echo Please run install_windows.bat first.
    pause
    exit /b 1
)

:: Activate virtual environment properly
call ".venv\Scripts\activate.bat"

:: Check if required directories exist
if not exist "data" mkdir data
if not exist "models" mkdir models
if not exist "logs" mkdir logs
if not exist "history" mkdir history

:START_SERVER
:: Ensure all required pair/timeframe models exist before monitoring starts.
echo Checking required cloud models...
".venv\Scripts\python.exe" ensure_cloud_models_ready.py
if errorlevel 1 (
    echo.
    echo Required models are still missing. Server will retry in 60 seconds.
    echo Check GitHub token, workflow status, MT5 connection, and Market Watch symbols.
    timeout /t 60 /nobreak
    goto START_SERVER
)
echo.

:: Start the server
echo Starting FastAPI server...
echo.
echo Dashboard: http://localhost:8000
echo API Docs:  http://localhost:8000/docs
echo.
echo This window will auto-restart the server if it crashes.
echo Press Ctrl+C to stop.
echo.

:: Run without --reload for unattended operation.
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 0.0.0.0 --port 8000

echo.
echo Server stopped or crashed. Restarting in 15 seconds...
timeout /t 15 /nobreak
goto START_SERVER
