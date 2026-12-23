@echo off
title npmvslam - run_reference
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH=%~dp0vendor;%~dp0"
set "MPLBACKEND=Agg"
set "TORCH_HOME=%~dp0vendor\torch-cache"
set "PY=E:\.conda\envs\skysplat\python.exe"
if defined NPMVSLAM_PYTHON set "PY=%NPMVSLAM_PYTHON%"
"%PY%" -X utf8 -u "experiments\reference_sequence.py"
set "RC=%errorlevel%"
echo Exit code %RC%
pause
exit /b %RC%

