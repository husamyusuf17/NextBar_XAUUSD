@echo off
title NextBar XAUUSD (gold)
cd /d "%~dp0App"

echo Checking Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo Python was not found. Install Python 3.12 from python.org and tick "Add Python to PATH".
    pause
    exit /b
)

echo Installing the needed packages (first time only, may take a minute)...
python -m pip install -q -r requirements.txt

echo Starting NextBar... your browser will open at http://localhost:8501
echo Close this window to stop the app.
python -m streamlit run app.py
pause
