@echo off
title npmvslam - run_windows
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
if not exist "%PY%" (
 echo Missing Python: "%PY%"
 exit /b 1
)
if "%~1"=="" (
 "%PY%" -X utf8 -u run.py configs/TUM_RGBD/freiburg1_desk.yaml --frames 4 --no-refine --no-metrics --render --neighbor-cache-mb 512
 if errorlevel 1 (pause & exit /b 1)
 pause
 exit /b
)
"%PY%" -X utf8 -u run.py %*
exit /b %errorlevel%
