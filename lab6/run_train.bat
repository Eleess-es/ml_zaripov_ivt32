@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Environment not found. Run:
    echo   python -m venv .venv
    echo   .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)
".venv\Scripts\python.exe" train_cnn.py %*
if errorlevel 1 pause
