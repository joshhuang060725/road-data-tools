@echo off
setlocal
set "ROOT=%~dp0"
set "DATA_ROOT=%~1"
if "%DATA_ROOT%"=="" set "DATA_ROOT=D:\Lab\outputs\dataset1116_finish"
cd /d "%ROOT%"
set "PYTHON="
if exist "D:\SummerLab\.venv-cuda\Scripts\python.exe" set "PYTHON=D:\SummerLab\.venv-cuda\Scripts\python.exe"
if not defined PYTHON (
  py -3 --version >nul 2>nul
  if not errorlevel 1 set "PYTHON=py -3"
)
if not defined PYTHON (
  python --version >nul 2>nul
  if not errorlevel 1 set "PYTHON=python"
)
if not defined PYTHON (
  echo Python 3 was not found. Install Python 3.10 or newer, then retry.
  pause
  exit /b 2
)
%PYTHON% run_viewer.py --root "%DATA_ROOT%" --host 127.0.0.1 --port 8766 --open-browser
if errorlevel 1 pause
