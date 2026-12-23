@echo off
setlocal
if not defined TCNN_CUDA_ARCHITECTURES (echo Set TCNN_CUDA_ARCHITECTURES first. & exit /b 1)
nvcc -O3 -std=c++17 -arch=sm_%TCNN_CUDA_ARCHITECTURES% -shared -Xcompiler=/MD "%~dp0neighbors.cu" -o "%~dp0surface_grid.dll"
