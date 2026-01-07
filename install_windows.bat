@echo off
echo =====================================================
echo  Automate Analysis Forex - Installation
echo =====================================================
echo.

:: Change to the directory where the batch file is located
cd /d "%~dp0"

:: Check Python version
python --version 2>nul
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.11+ from https://python.org
    pause
    exit /b 1
)

:: Create virtual environment if not exists
if not exist ".venv" (
    echo Creating virtual environment...
    python -m venv .venv
)

:: Activate virtual environment
echo Activating virtual environment...
call .venv\Scripts\activate.bat

:: Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip

:: Install requirements
echo Installing requirements...
pip install -r requirements.txt

:: Install TA-Lib from local wheel
echo.
echo Installing TA-Lib from local wheel...
if exist "ta_lib-0.6.3-cp311-cp311-win_amd64.whl" (
    pip install ta_lib-0.6.3-cp311-cp311-win_amd64.whl
    echo TA-Lib installed successfully!
) else (
    echo WARNING: TA-Lib wheel not found!
    echo Please ensure ta_lib-0.6.3-cp311-cp311-win_amd64.whl is in the project folder.
    echo Download from: https://github.com/cgohlke/talib-build/releases
)

:: Create necessary directories
echo.
echo Creating directories...
if not exist "data" mkdir data
if not exist "models" mkdir models
if not exist "logs" mkdir logs
if not exist "history" mkdir history
if not exist "catboost_info" mkdir catboost_info

:: Copy .env.example if .env doesn't exist
if not exist ".env" (
    if exist ".env.example" (
        echo Creating .env from .env.example...
        copy .env.example .env
        echo.
        echo IMPORTANT: Please edit .env file and add your configuration!
    ) else (
        echo Creating default .env file...
        (
            echo # Telegram Configuration
            echo TELEGRAM_BOT_TOKEN=your_telegram_bot_token_here
            echo TELEGRAM_CHAT_ID=your_telegram_chat_id_here
            echo.
            echo # MT5 Auto Trading ^(optional^)
            echo MT5_AUTO_TRADE=false
            echo MT5_PARTIAL_CLOSE=true
            echo MT5_TRAILING_STOP=true
            echo MT5_TRAILING_STOP_PIPS=20
            echo MT5_LOT_SIZE=0.01
        ) > .env
        echo.
        echo IMPORTANT: Please edit .env file and add your Telegram credentials!
    )
)

echo.
echo =====================================================
echo  Installation Complete!
echo =====================================================
echo.
echo Directory structure created:
echo   - data/     : Active signals, MT5 trades data
echo   - models/   : Trained ML models
echo   - logs/     : Application logs
echo   - history/  : Trade history, partial closes
echo.
echo Next steps:
echo 1. Edit .env file with your Telegram Bot Token and Chat ID
echo 2. ^(Optional^) Configure MT5 auto trading settings in .env
echo 3. Run start_windows.bat to start the server
echo.
pause
