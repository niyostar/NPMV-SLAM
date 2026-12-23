Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
if (!$env:REPLICA_RUN_LOG) { $env:REPLICA_RUN_LOG = Join-Path (Get-Location) ("npmvslam-"+(Get-Date -Format yyyyMMdd-HHmmss)+".log") }
$ErrorActionPreference='Continue'
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
$start=Get-Date
$log=$env:REPLICA_RUN_LOG
"npmvslam | Started $start | 2000 frames | RTX 4070 | CUDA features | color refinement + TSDF" | Tee-Object -FilePath $log
"Log: $log" | Tee-Object -FilePath $log -Append
& .\run_windows.cmd configs/Replica/room0.yaml --no-mesh-eval --neighbor-cache-mb 0 2>&1 | ForEach-Object { "$((Get-Date).ToString('HH:mm:ss'))  $_" } | Tee-Object -FilePath $log -Append
$rc=$LASTEXITCODE
"Finished $(Get-Date) | elapsed $((Get-Date)-$start) | exit code $rc" | Tee-Object -FilePath $log -Append
exit $rc
