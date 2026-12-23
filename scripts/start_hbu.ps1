<#
.SYNOPSIS
  One-click start of HBU from a copy of the project folder (used by START_HBU.cmd).

.DESCRIPTION
  1. Python 3.12: the bundled runtime (runtime\python, added by MAKE_TRANSFER_ZIP.cmd), else an
     installed Python 3.12 ("py -3.12" or "python"), else it installs Python 3.12 for this user
     with winget (needs the internet once).
  2. The virtual environment .venv: created if missing, re-created if it was copied from another
     PC and points to a Python that does not exist here (the old one is renamed, not deleted).
  3. Packages: checked by importing them; installed only if something is missing. Offline from
     the bundled wheelhouse (wheelhouse\ or build\wheelhouse\) when present, else from the
     internet (PyTorch CPU index). Exact versions from installer\requirements-lock.txt, installed
     with --no-deps (the lock is complete; it keeps the headless OpenCV, as the installer does).
  4. Model files are checked; missing ones (a copy from GitHub has no weights) are downloaded once with
     scripts\prefetch_models.py. The built React client is checked.
  5. Starts HBU (API + web client) on the first free port of 8000, 8100, 8200 and opens the
     browser. Keep the window open while HBU runs; close it (or press Ctrl+C) to stop.

  Nothing is sent anywhere by HBU itself; the internet is used only to install what is missing.
#>
param([switch]$NoBrowser, [switch]$CheckOnly)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root
$Venv = Join-Path $Root '.venv'
$VenvPy = Join-Path $Venv 'Scripts\python.exe'
$Lock = Join-Path $Root 'installer\requirements-lock.txt'
$Imports = 'import torch, torchvision, cv2, ultralytics, mediapipe, sklearn, fastapi, uvicorn, multipart, yaml, pydantic, psutil, pyttsx3'

function Say($msg, $color = 'Gray') { Write-Host $msg -ForegroundColor $color }
function Fail($msg) { Say ''; Say "ERROR: $msg" Red; exit 1 }
function Invoke-Exe([string]$exe, [string[]]$exeArgs) {
    # native tools write progress to stderr: never treat that as a failure (Windows PowerShell 5.1)
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    try { & $exe @exeArgs 2>&1 | ForEach-Object { "$_" } | Write-Host; return $LASTEXITCODE } finally { $ErrorActionPreference = $old }
}
function Get-PyVersion([string]$exe, [string[]]$pre = @()) {
    try {
        $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        $v = & $exe @pre -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        $ErrorActionPreference = $old
        if ($LASTEXITCODE -eq 0) { return "$v".Trim() }
    } catch {}
    return $null
}

Say '=== HBU Assistive Monitor: setup check and start ===' Cyan
Say "Folder: $Root"

# ---------------------------------------------------------------- 1. Python 3.12
function Find-Python {
    $bundled = Join-Path $Root 'runtime\python\python.exe'
    if ((Test-Path $bundled) -and (Get-PyVersion $bundled) -eq '3.12') { return @{ exe = $bundled; pre = @(); how = 'bundled runtime' } }
    if (Get-Command py -ErrorAction SilentlyContinue) {
        if ((Get-PyVersion 'py' @('-3.12')) -eq '3.12') { return @{ exe = 'py'; pre = @('-3.12'); how = 'py launcher' } }
    }
    foreach ($cand in @('python', "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe", 'C:\Program Files\Python312\python.exe')) {
        if ((Get-Command $cand -ErrorAction SilentlyContinue) -and (Get-PyVersion $cand) -eq '3.12') { return @{ exe = $cand; pre = @(); how = $cand } }
    }
    return $null
}

$venvOk = (Test-Path $VenvPy) -and ((Get-PyVersion $VenvPy) -eq '3.12')
$py = $null
if (-not $venvOk) {
    Say '[1/5] Looking for Python 3.12 ...'
    $py = Find-Python
    if (-not $py) {
        if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
            Fail 'Python 3.12 is not installed and winget is not available. Install Python 3.12 (64-bit) from https://www.python.org/downloads/ (tick "Add python.exe to PATH"), then run START_HBU.cmd again.'
        }
        Say '      Python 3.12 not found: installing it for this user with winget (internet needed, a few minutes) ...' Yellow
        $code = Invoke-Exe 'winget' @('install', '-e', '--id', 'Python.Python.3.12', '--scope', 'user', '--silent', '--accept-package-agreements', '--accept-source-agreements')
        $env:Path = [Environment]::GetEnvironmentVariable('Path', 'User') + ';' + [Environment]::GetEnvironmentVariable('Path', 'Machine')
        $py = Find-Python
        if (-not $py) { Fail "Python 3.12 could not be installed automatically (winget exit $code). Install it from https://www.python.org/downloads/ and run START_HBU.cmd again." }
    }
    Say "      Using Python 3.12 ($($py.how))" Green
} else {
    Say '[1/5] Python 3.12 environment found (.venv)' Green
}

# ---------------------------------------------------------------- 2. virtual environment
if (-not $venvOk) {
    if (Test-Path $Venv) {
        $old = "$Venv.broken_" + (Get-Date -Format 'yyyyMMdd_HHmmss')
        Say "[2/5] The existing .venv does not work on this PC (copied from another computer?): renaming it to $(Split-Path $old -Leaf)" Yellow
        Rename-Item $Venv $old
    } else { Say '[2/5] Creating the virtual environment .venv ...' }
    $code = Invoke-Exe $py.exe ($py.pre + @('-m', 'venv', $Venv))
    if ($code -ne 0 -or -not (Test-Path $VenvPy)) { Fail 'Could not create the virtual environment (.venv).' }
    Say '      .venv created' Green
} else { Say '[2/5] Virtual environment OK' Green }

# ---------------------------------------------------------------- 3. packages
$env:PYTHONPATH = Join-Path $Root 'src'
function Test-Imports { (Invoke-Exe $VenvPy @('-c', $Imports)) -eq 0 }
Say '[3/5] Checking the Python packages ...'
$old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
& $VenvPy -c $Imports *> $null
$haveAll = ($LASTEXITCODE -eq 0); $ErrorActionPreference = $old
if ($haveAll) {
    Say '      All packages present' Green
} else {
    if (-not (Test-Path $Lock)) { Fail "The package list $Lock is missing from this copy." }
    $wheels = @((Join-Path $Root 'wheelhouse'), (Join-Path $Root 'build\wheelhouse')) | Where-Object { Test-Path (Join-Path $_ '*.whl') } | Select-Object -First 1
    if ($wheels) {
        Say "      Installing packages offline from $wheels (about 5-10 minutes on the first start) ..." Yellow
        $code = Invoke-Exe $VenvPy @('-m', 'pip', 'install', '--no-index', '--no-deps', '--no-compile', '--find-links', $wheels, '--disable-pip-version-check', '-r', $Lock)
    } else {
        Say '      Installing packages from the internet (about 1 GB, 5-15 minutes) ...' Yellow
        $code = Invoke-Exe $VenvPy @('-m', 'pip', 'install', '--no-deps', '--no-compile', '--disable-pip-version-check', '--extra-index-url', 'https://download.pytorch.org/whl/cpu', '-r', $Lock)
    }
    if ($code -ne 0) { Fail 'Installing the packages failed (see the messages above). Check the internet connection and run START_HBU.cmd again.' }
    if (-not (Test-Imports)) { Fail 'The packages were installed but cannot be imported (see the messages above).' }
    Say '      Packages installed' Green
}

# ---------------------------------------------------------------- 4. models and web client
Say '[4/5] Checking model files and the web client ...'
$models = @('yolov8n.pt', 'yolov8n-pose.pt', 'yoloe-11s-seg-pf.pt', 'yolov8m.pt', 'hand_landmarker.task',
            'activity_clf.joblib', 'body_action_clf.joblib')
$missing = $models | Where-Object { -not (Test-Path (Join-Path $Root "models\$_")) }
if ($missing) {
    # a copy from GitHub has no weight files (too large for git): fetch them once (internet), before going offline
    Say "      Missing model files: $($missing -join ', '). Downloading them once (about 110 MB, internet needed) ..." Yellow
    $code = Invoke-Exe $VenvPy @((Join-Path $Root 'scripts\prefetch_models.py'))
    $still = $models | Where-Object { -not (Test-Path (Join-Path $Root "models\$_")) }
    if ($still) {
        Say "      Still missing: $($still -join ', '). HBU starts anyway: fall monitoring needs only the pose model; without the others the object detection is reduced (no internet?)." Yellow
        if ($still -contains 'yolov8n-pose.pt') { Fail 'The pose model (models\yolov8n-pose.pt) is needed for fall monitoring. Connect to the internet once and run START_HBU.cmd again.' }
    } else { Say '      Model files downloaded' Green }
} else { Say '      Model files present (7)' Green }
if (-not (Test-Path (Join-Path $Root 'src\hbu\app\web\index.html'))) {
    if (Get-Command npm -ErrorAction SilentlyContinue) {
        Say '      Building the web client (npm) ...' Yellow
        Push-Location (Join-Path $Root 'frontend')
        $c1 = Invoke-Exe 'npm' @('install', '--no-fund', '--no-audit'); $c2 = Invoke-Exe 'npm' @('run', 'build')
        Pop-Location
        if ($c1 -ne 0 -or $c2 -ne 0) { Fail 'Building the web client failed.' }
    } else { Fail 'The web client (src\hbu\app\web) is missing from this copy and Node.js is not installed to build it.' }
} else { Say '      Web client present' Green }

if ($CheckOnly) { Say ''; Say 'Everything is in place (check only: not starting).' Green; exit 0 }

# ---------------------------------------------------------------- 5. start
$port = @(8000, 8100, 8200) | Where-Object { -not (Get-NetTCPConnection -State Listen -LocalPort $_ -ErrorAction SilentlyContinue) } | Select-Object -First 1
if (-not $port) { Fail 'Ports 8000, 8100 and 8200 are all in use. Close the other program (or another HBU) and try again.' }
$env:HBU_API_PORT = "$port"
$env:YOLO_OFFLINE = '1'
foreach ($n in 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN') { Remove-Item "Env:$n" -ErrorAction SilentlyContinue }
Say ''
Say "[5/5] Starting HBU at http://localhost:$port/app/  (the first start loads the models: about 30-60 s)" Green
Say '      Keep this window open while HBU runs. Close it or press Ctrl+C to stop.' Cyan
Say '      Assistive aid, not a medical device. It needs the consent of anyone filmed.'
$launchArgs = @('-m', 'hbu.app.launcher')
if ($NoBrowser) { $launchArgs += '--no-browser' }
& $VenvPy @launchArgs
