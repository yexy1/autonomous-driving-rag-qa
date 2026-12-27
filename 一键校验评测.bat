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
echo Running One-Click Verification Suite (v0.1.5-final) ...
%PY_CMD% verify_all.py
pause
