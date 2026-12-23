@echo off
title npmvslam - run_replica
setlocal
cd /d "%~dp0"
if not exist "H:\nerf\Replica\room0\traj.txt" (
 echo Cannot find H:\nerf\Replica\room0\traj.txt
 echo Check the data drive or use run_windows.cmd with --input_folder.
 pause
 exit /b 2
)
call "%~dp0run_windows.cmd" configs/Replica/room0.yaml --frames 26 --no-refine --no-mesh --neighbor-cache-mb 0
set "RC=%errorlevel%"
echo Exit code %RC%
pause
exit /b %RC%
