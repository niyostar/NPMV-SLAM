@echo off
title npmvslam - run_replica_full
setlocal
cd /d "%~dp0"
if not exist "H:\nerf\Replica\room0\traj.txt" (
 echo Missing Replica room0. Check H:\nerf\Replica.
 pause
 exit /b 2
)
echo Replica room0 full sequence, including final color refinement and TSDF.
call "%~dp0run_windows.cmd" configs/Replica/room0.yaml --no-mesh-eval --neighbor-cache-mb 0
set "RC=%errorlevel%"
echo Exit code %RC%
pause
exit /b %RC%
