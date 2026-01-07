@echo off
echo =====================================================
echo  Automate Analysis Forex - Starting Server
echo =====================================================
echo.

:: Activate virtual environment
if not exist ".venv\Scripts\activate.bat" (
    echo ERROR: Virtual environment not found!
    echo Please run install_windows.bat first.
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat

:: Check if required directories exist
if not exist "data" mkdir data
if not exist "models" mkdir models
if not exist "logs" mkdir logs
if not exist "history" mkdir history

:: Start the server
echo Starting FastAPI server...
echo.
echo Dashboard: http://localhost:8000
echo API Docs:  http://localhost:8000/docs
echo.
echo Press Ctrl+C to stop
echo.

python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
