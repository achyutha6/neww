<#
.SYNOPSIS
  Start the HBU Tea Assistant locally: FastAPI backend + Streamlit UI, then open the browser.

.DESCRIPTION
  - Uses the project's .venv (create it first, see README "Run locally on Windows").
  - Loads .env if present (values are never printed). HF_TOKEN is ignored and removed from
    the services' environment: nothing here deploys anything.
  - VLM: offline mock by default; Claude is used only if ANTHROPIC_API_KEY is set.
  - Both services listen on 127.0.0.1 only. Logs: outputs\logs\. Stop with stop_local.ps1.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\run_local.ps1
  powershell -ExecutionPolicy Bypass -File .\run_local.ps1 -NoBrowser -UiPort 8502
#>
param(
    [int]$UiPort = 0,
    [int]$ApiPort = 0,
    [switch]$NoBrowser,
    [int]$TimeoutSec = 120
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    Write-Host "No virtual environment at .venv. Create it first (README: 'Run locally on Windows')." -ForegroundColor Red
    exit 1
}

# Deployment credentials are never used by the local run.
foreach ($name in 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN') { Remove-Item "Env:$name" -ErrorAction SilentlyContinue }

# .env -> environment of this launcher (inherited by the two services). Existing variables win.
$envFile = Join-Path $root '.env'
if (Test-Path $envFile) {
    foreach ($line in Get-Content $envFile) {
        $t = $line.Trim()
        if ($t -eq '' -or $t.StartsWith('#') -or -not $t.Contains('=')) { continue }
        $key, $value = $t.Split('=', 2)
        $key = $key.Trim()
        $value = $value.Trim().Trim('"').Trim("'")
        if ($key -in 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN' -or $value -eq '') { continue }
        if (-not (Test-Path "Env:$key")) { Set-Item "Env:$key" $value }
    }
    Write-Host 'Loaded settings from .env'
}

if ($UiPort -eq 0) { $UiPort = if ($env:HBU_UI_PORT) { [int]$env:HBU_UI_PORT } else { 8501 } }
if ($ApiPort -eq 0) { $ApiPort = if ($env:HBU_API_PORT) { [int]$env:HBU_API_PORT } else { 8000 } }

if ($env:ANTHROPIC_API_KEY) {
    Write-Host 'VLM: Claude (ANTHROPIC_API_KEY is set), mock as fallback'
} elseif (-not $env:HBU_VLM__BACKENDS) {
    $env:HBU_VLM__BACKENDS = '[mock]'
    Write-Host 'VLM: offline mock (no ANTHROPIC_API_KEY)'
}

function Test-PortInUse([int]$Port) {
    $null -ne (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
}

function Wait-Url([string]$Url, [int]$Seconds) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $r = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3
            if ($r.StatusCode -eq 200) { return $true }
        } catch { Start-Sleep -Milliseconds 700 }
    }
    return $false
}

$logDir = Join-Path $root 'outputs\logs'
New-Item -ItemType Directory -Force $logDir | Out-Null
$pidFile = Join-Path $root 'outputs\run_local.pids'

foreach ($p in $ApiPort, $UiPort) {
    if (Test-PortInUse $p) {
        Write-Host "Port $p is already in use. If HBU is already running, run stop_local.ps1 first, or pass -UiPort/-ApiPort." -ForegroundColor Red
        exit 1
    }
}

$env:PYTHONUNBUFFERED = '1'
$env:MPLBACKEND = 'Agg'

# Each service runs under a hidden cmd.exe that writes its log. Start-Process without
# -Redirect* uses ShellExecute, so the services inherit none of this launcher's handles
# (with -Redirect* they would hold a piped stdout open and callers would hang).
function Start-HbuService([string]$Arguments, [string]$LogName) {
    $log = Join-Path $logDir $LogName
    $line = "`"`"$python`" $Arguments > `"$log`" 2>&1`""
    Start-Process -FilePath 'cmd.exe' -ArgumentList '/c', $line -WorkingDirectory $root -WindowStyle Hidden -PassThru
}

Write-Host "Starting FastAPI on http://127.0.0.1:$ApiPort ..."
$api = Start-HbuService "-m uvicorn hbu.app.api:app --host 127.0.0.1 --port $ApiPort --log-level warning" 'api.log'

Write-Host "Starting Streamlit on http://localhost:$UiPort ..."
$ui = Start-HbuService ("-m streamlit run src/hbu/app/ui.py --server.port $UiPort --server.address 127.0.0.1 " + `
    '--server.headless true --server.maxUploadSize 200 --browser.gatherUsageStats false') 'ui.log'

Set-Content -Path $pidFile -Value "$($api.Id)`n$($ui.Id)" -Encoding ascii

$apiOk = Wait-Url "http://127.0.0.1:$ApiPort/health" $TimeoutSec
$uiOk = Wait-Url "http://127.0.0.1:$UiPort/_stcore/health" $TimeoutSec

if (-not ($apiOk -and $uiOk)) {
    if (-not $apiOk) { Write-Host "API did not become healthy; see outputs\logs\api.log" -ForegroundColor Red }
    if (-not $uiOk) { Write-Host "UI did not become healthy; see outputs\logs\ui.log" -ForegroundColor Red }
    & (Join-Path $root 'stop_local.ps1') -Quiet
    exit 1
}

Write-Host ''
Write-Host 'HBU Tea Assistant is running:' -ForegroundColor Green
Write-Host "  UI   http://localhost:$UiPort"
Write-Host "  API  http://127.0.0.1:$ApiPort  (docs: http://127.0.0.1:$ApiPort/docs)"
Write-Host '  Stop: .\stop_local.ps1   (or double-click stop_local.bat)'
if (-not $NoBrowser) { Start-Process "http://localhost:$UiPort" }
