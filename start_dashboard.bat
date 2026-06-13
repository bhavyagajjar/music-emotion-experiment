@echo off
REM MusicEmo Lab — Backend Setup and Launch
REM Run this once to install dependencies, then double-click to start the server.
REM ──────────────────────────────────────────────────────────────────────────────

echo.
echo  MusicEmo Lab — Backend Setup
echo  ─────────────────────────────
echo.

REM Check Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo  ERROR: Python not found on PATH.
    echo  Install Python from https://python.org and ensure it is added to PATH.
    pause
    exit /b 1
)

echo  Installing dependencies...
python -m pip install -r requirements.txt --quiet

if errorlevel 1 (
    echo.
    echo  ERROR: pip install failed. Check your internet connection.
    pause
    exit /b 1
)

echo.
echo  Starting backend server...
echo  Open http://localhost:5000 in Chrome once the server is running.
echo  Press Ctrl+C to stop the server.
echo.

python app.py

pause
