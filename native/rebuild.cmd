@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "DEFAULT_ENV=E:\.conda\envs\skysplat"
set "CUDA_HOME=%DEFAULT_ENV%\Library"
set "CUDA_PATH=%CUDA_HOME%"
set "PATH=%DEFAULT_ENV%;%DEFAULT_ENV%\Scripts;%CUDA_HOME%\bin;%PATH%"
set "DISTUTILS_USE_SDK=1"
set "MSSdk=1"
set "MAX_JOBS=3"
if not defined TCNN_CUDA_ARCHITECTURES set "TCNN_CUDA_ARCHITECTURES=89"
set "PYTHONUTF8=1"
set "LIB=%CUDA_HOME%\lib;%LIB%"
set "INCLUDE=%CUDA_HOME%\include;%INCLUDE%"
cd /d "%~dp0"
"%DEFAULT_ENV%\python.exe" -X utf8 rebuild.py %*
exit /b %errorlevel%
