@echo off
echo ============================================
echo   STT Feature - AI Voice to Text
echo ============================================
echo.

cd /d "%~dp0"

REM Check for Python
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Python is not installed or not in PATH.
    echo Please install Python 3.10+ from https://python.org
    pause
    exit /b 1
)

REM Create virtual environment if it doesn't exist
if not exist ".venv" (
    echo Creating virtual environment...
    python -m venv .venv
    echo.
)

REM Activate and install
call .venv\Scripts\activate.bat

REM Install dependencies if needed
pip show fastapi >nul 2>&1
if %errorlevel% neq 0 (
    echo Installing dependencies...
    pip install -r requirements.txt
    echo.
)

echo Starting web server at http://localhost:8000
echo Press Ctrl+C to stop.
echo.
python -m uvicorn server:app --host 0.0.0.0 --port 8000 --reload

pause
