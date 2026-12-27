@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PY_CMD="
where python >nul 2>nul && set "PY_CMD=python"
if "%PY_CMD%"=="" (
    where py >nul 2>nul && set "PY_CMD=py -3"
)
if "%PY_CMD%"=="" (
    echo [Error] Python 3 not found in PATH. Please install Python 3.10+ first.
    pause
    exit /b 1
)
echo Starting AD-QA Prototype (v0.1.5-final) ...
echo Please keep this window open while using http://127.0.0.1:8000
%PY_CMD% app.py --open
if errorlevel 1 (
    echo.
    echo [Error] Failed to start. Have you run: pip install -r requirements.txt ?
)
pause
