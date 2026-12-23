@echo off
setlocal
where cl.exe >nul 2>&1
if errorlevel 1 (
 echo Open the Visual Studio x64 Developer Command Prompt first.
 exit /b 1
)
if not defined CUDA_HOME if defined CUDA_PATH set "CUDA_HOME=%CUDA_PATH%"
if not defined CUDA_HOME if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\Library\bin\nvcc.exe" set "CUDA_HOME=%CONDA_PREFIX%\Library"
if not defined CUDA_HOME (
 echo Set CUDA_HOME to the CUDA toolkit directory.
 exit /b 1
)
if not defined TCNN_CUDA_ARCHITECTURES (
 echo Set TCNN_CUDA_ARCHITECTURES to your GPU compute capability without the decimal point.
 exit /b 1
)
set "CUDA_PATH=%CUDA_HOME%"
set "PATH=%CUDA_HOME%\bin;%PATH%"
set "DISTUTILS_USE_SDK=1"
set "MSSdk=1"
if not defined MAX_JOBS set "MAX_JOBS=3"
set "PYTHONUTF8=1"
set "LIB=%CUDA_HOME%\lib\x64;%CUDA_HOME%\lib;%LIB%"
set "INCLUDE=%CUDA_HOME%\include;%INCLUDE%"
set "PY=python"
if defined NPMVSLAM_PYTHON set "PY=%NPMVSLAM_PYTHON%"
"%PY%" -X utf8 "%~dp0rebuild.py" %*
exit /b %errorlevel%
