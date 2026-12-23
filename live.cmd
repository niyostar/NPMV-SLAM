@echo off
setlocal
cd /d "%~dp0"
title npmvslam - Replica room0
chcp 65001 >nul
pwsh.exe -NoProfile -File ".\scripts\live.ps1"
pause
