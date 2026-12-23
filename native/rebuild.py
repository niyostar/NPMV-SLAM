# Modified for npmvslam. See NOTICE for attribution and changes.
"""Compile the encoding-only tcnn extension and spatial index into a temporary folder.

Run under the Visual Studio and CUDA environment configured by rebuild.cmd.
"""
from pathlib import Path
import sys
import tempfile
import os
import shutil
import subprocess

native=Path(__file__).resolve().parent
target=native.parent/'vendor'
source=Path(sys.argv[1] if len(sys.argv)>1 else os.environ.get('TCNN_SOURCE', 'tiny-cuda-nn')).resolve()
if not (source/'CMakeLists.txt').exists():
    raise SystemExit('Pass the path to the original tiny-cuda-nn source directory')
arch=os.environ.get('TCNN_CUDA_ARCHITECTURES','89')
if not arch.isdecimal():
    raise ValueError('Use a single compute capability, for example 89')
with tempfile.TemporaryDirectory(prefix='ps_build_') as tmp:
    path=Path(tmp)
    build=path/'tcnn'
    for sub in ('include','dependencies','src','bindings/torch/tinycudann'):
        shutil.copytree(source/sub,build/sub,ignore=shutil.ignore_patterns('build','.git','__pycache__','rtc'))
    shutil.copyfile(source/'CMakeLists.txt',build/'CMakeLists.txt')
    for filename,dest in (('rtc_kernel.cu','src'),('bindings.cpp','bindings/torch/tinycudann'),('setup.py','bindings/torch')):
        shutil.copyfile(native/'tcnn-build'/filename,build/dest/filename)
    subprocess.run([sys.executable,'setup.py','--no-networks','build_ext','--build-lib',str(path/'compiled')],
                   cwd=build/'bindings/torch',check=True)
    subprocess.run(['nvcc','-O3','-std=c++17','-arch=sm_'+arch,'-shared','-Xcompiler=/MD',
                    str(native/'neighbors.cu'),'-o',str(path/'point_grid.dll')],cwd=path,check=True)
    subprocess.run(['nvcc','-O3','-std=c++17','-arch=sm_'+arch,'-shared','-Xcompiler=/MD',
                    str(native/'gather.cu'),'-o',str(path/'gather.dll')],cwd=path,check=True)
    pyd=next((path/'compiled'/'tinycudann_bindings').glob('*.pyd'))
    (target/'tinycudann_bindings').mkdir(parents=True, exist_ok=True)
    shutil.copytree(build/'bindings/torch/tinycudann', target/'tinycudann', dirs_exist_ok=True)
    shutil.copyfile(pyd,target/'tinycudann_bindings'/pyd.name)
    shutil.copyfile(path/'point_grid.dll',native/'point_grid.dll')
    shutil.copyfile(path/'gather.dll',native/'gather.dll')
print('Built Windows extensions for sm_'+arch)

