@echo off
setlocal enabledelayedexpansion
title VoxSense AI - Female Voice Emotion Detection System

echo ============================================================================
echo   VOXSENSE AI - Female Voice Emotion Detection System (Windows 11 Launcher)
echo ============================================================================
echo.

cd /d "%~dp0"

REM 1. Verify Python installation
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Python was not found in your system PATH.
    echo Please install Python 3.10, 3.11, or 3.12 from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

python --version
echo.

REM 2. Create virtual environment if missing
if not exist ".venv\Scripts\python.exe" (
    echo [Setup] Creating isolated Python virtual environment (.venv)...
    python -m venv .venv
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

echo [Setup] Activating virtual environment...
call ".venv\Scripts\activate.bat"

REM 3. Install dependencies once
if not exist ".venv\.deps_installed" (
    echo [Setup] Upgrading pip and installing dependencies from requirements.txt...
    echo         This first-time setup may take 3-6 minutes depending on internet speed.
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if !errorlevel! neq 0 (
        echo.
        echo [ERROR] Dependency installation failed. Review the error message above.
        pause
        exit /b 1
    )
    echo installed > ".venv\.deps_installed"
    echo [Setup] All dependencies installed successfully!
) else (
    echo [Ready] Dependencies already installed in .venv.
    echo         (Delete .venv\.deps_installed if you want to reinstall packages.)
)

echo.
echo [Launch] Starting VoxSense AI Dashboard on http://localhost:8501 ...
echo          Press Ctrl+C in this window to stop the server.
echo.
streamlit run app.py --server.headless false --browser.gatherUsageStats false

pause
