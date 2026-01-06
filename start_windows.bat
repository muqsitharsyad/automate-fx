@echo off
echo =====================================================
echo  Automate Analysis Forex - Starting Server
echo =====================================================
echo.

:: Activate virtual environment
call .venv\Scripts\activate.bat

:: Start the server
echo Starting FastAPI server on http://localhost:8000
echo Press Ctrl+C to stop
echo.

python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
