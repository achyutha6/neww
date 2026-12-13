<#
.SYNOPSIS
  Stop the HBU services started by run_local.ps1 (FastAPI + Streamlit).

.DESCRIPTION
  Kills the process trees recorded in outputs\run_local.pids, then any leftover process
  whose command line is this project's uvicorn app or Streamlit UI. Nothing else is touched.
#>
param([switch]$Quiet)

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$pidFile = Join-Path $root 'outputs\run_local.pids'
$stopped = 0

if (Test-Path $pidFile) {
    foreach ($id in Get-Content $pidFile) {
        if ($id -match '^\d+$' -and (Get-Process -Id ([int]$id) -ErrorAction SilentlyContinue)) {
            & taskkill.exe /PID $id /T /F | Out-Null
            $stopped++
        }
    }
    Remove-Item $pidFile -ErrorAction SilentlyContinue
}

# Leftovers (e.g. the pid file was deleted): match on this project's service command lines only.
$leftovers = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match 'hbu\.app\.api:app' -or $_.CommandLine -match 'src[/\\]hbu[/\\]app[/\\]ui\.py' }
foreach ($p in $leftovers) {
    & taskkill.exe /PID $p.ProcessId /T /F 2>$null | Out-Null
    $stopped++
}

if (-not $Quiet) {
    if ($stopped -gt 0) { Write-Host 'HBU services stopped.' } else { Write-Host 'No HBU services were running.' }
}
