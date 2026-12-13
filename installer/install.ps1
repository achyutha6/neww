<#
.SYNOPSIS
  Installs (or repairs/updates) HBU Fall Monitor for the current user, fully offline.

.DESCRIPTION
  Run from the unpacked payload (HBU_Setup.exe does this). Per-user, no administrator rights:
    %LOCALAPPDATA%\HBU\app      the application (code, configs, models, docs)
    %LOCALAPPDATA%\HBU\python   Python 3.12 runtime (bundled)
    %LOCALAPPDATA%\HBU\venv     virtual environment, packages from the bundled wheelhouse (--no-index)
    %LOCALAPPDATA%\HBU\logs     install and run logs
  Re-running repairs or updates: .env, configs\*.local.*, logs and outputs (alert history)
  are never deleted; changed shipped configs are backed up first.

.PARAMETER InstallDir  Target folder (default %LOCALAPPDATA%\HBU).
.PARAMETER Silent      No dialogs, no launch (for scripted installs / tests).
.PARAMETER NoLaunch    Do not start the monitor at the end.
.PARAMETER NoShortcuts Do not create shortcuts or the Apps & features entry.
.PARAMETER Portable    Set up in place (the payload folder itself), no shortcuts or registry.
#>
param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA 'HBU'),
    [switch]$Silent,
    [switch]$NoLaunch,
    [switch]$NoShortcuts,
    [switch]$Portable
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Payload = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$InstallDir = [IO.Path]::GetFullPath($InstallDir.TrimEnd('\', '.'))
if ($Portable) { $InstallDir = $Payload; $NoShortcuts = $true }
$Version = (Get-Content (Join-Path $Payload 'VERSION.txt') -ErrorAction SilentlyContinue | Select-Object -First 1)
$Logs = Join-Path $InstallDir 'logs'
New-Item -ItemType Directory -Force $Logs | Out-Null
$LogFile = Join-Path $Logs ("install_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss'))

function Log([string]$msg) {
    $line = "{0}  {1}" -f (Get-Date -Format 'HH:mm:ss'), $msg
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
    Write-Host $line
}

function Fail([string]$msg) {
    Log "ERROR: $msg"
    if (-not $Silent) {
        Add-Type -AssemblyName System.Windows.Forms
        [void][System.Windows.Forms.MessageBox]::Show("HBU setup failed:`n`n$msg`n`nLog: $LogFile", 'HBU Fall Monitor',
            'OK', 'Error')
    }
    exit 1
}

function Invoke-Robocopy([string]$from, [string]$to, [string[]]$extra) {
    $rcArgs = @($from, $to, '/MIR', '/R:2', '/W:1', '/NP', '/NFL', '/NDL', '/NJH', '/NJS') + $extra
    & robocopy @rcArgs | Out-Null
    if ($LASTEXITCODE -ge 8) { Fail "copying $from failed (robocopy $LASTEXITCODE)" }
}

function Invoke-Exe([string]$exe, [string[]]$exeArgs, [switch]$ToLogOnly) {
    # Native programs write warnings to stderr; under ErrorActionPreference=Stop PowerShell 5.1
    # would turn them into errors. Run with Continue and judge by the exit code only.
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $exe @exeArgs 2>&1 | ForEach-Object {
            if ($ToLogOnly) { Add-Content -Path $LogFile -Value "  $_" -Encoding UTF8 } else { Log "  $_" }
        }
        return $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $old
    }
}

function New-Shortcut([string]$path, [string]$target, [string]$arguments, [string]$workdir, [string]$icon, [string]$desc) {
    $s = (New-Object -ComObject WScript.Shell).CreateShortcut($path)
    $s.TargetPath = $target; $s.Arguments = $arguments; $s.WorkingDirectory = $workdir
    if ($icon) { $s.IconLocation = $icon }
    $s.Description = $desc
    $s.Save()
}

try {
    Log "HBU Fall Monitor $Version - install into $InstallDir (portable: $Portable)"
    # ------------------------------------------------------------------ checks
    if (-not [Environment]::Is64BitOperatingSystem) { Fail 'A 64-bit Windows 10 or 11 is required.' }
    $build = [Environment]::OSVersion.Version.Build
    if ($build -lt 10240) { Fail "Windows 10 or 11 is required (this is build $build)." }
    $drive = Get-PSDrive -Name ($InstallDir.Substring(0, 1))
    if ($drive.Free -lt 3GB) { Fail ("Not enough disk space: 3 GB needed, {0:N1} GB free." -f ($drive.Free / 1GB)) }

    # ------------------------------------------------------------------ stop a running copy
    $venvPy = Join-Path $InstallDir 'venv\Scripts\python.exe'
    if (Test-Path $venvPy) {
        Log 'Stopping a running HBU Monitor (if any) ...'
        Push-Location (Join-Path $InstallDir 'app')
        Invoke-Exe $venvPy @('-m', 'hbu.app.launcher', '--stop') -ToLogOnly | Out-Null
        Pop-Location
        Start-Sleep -Seconds 2
    }

    if (-not $Portable) {
        # -------------------------------------------------------------- application (keeps the user's files)
        $appDir = Join-Path $InstallDir 'app'
        $configs = Join-Path $appDir 'configs'
        if (Test-Path $configs) {
            $backup = Join-Path $InstallDir ("backup\configs_{0}" -f (Get-Date -Format 'yyyyMMdd_HHmmss'))
            $changed = Get-ChildItem $configs -Recurse -File | Where-Object {
                $_.Name -notlike '*.local.*' -and (Test-Path (Join-Path $Payload ('app\configs\' + $_.FullName.Substring($configs.Length + 1)))) -and
                (Get-FileHash $_.FullName).Hash -ne (Get-FileHash (Join-Path $Payload ('app\configs\' + $_.FullName.Substring($configs.Length + 1)))).Hash
            }
            if ($changed) {
                New-Item -ItemType Directory -Force $backup | Out-Null
                $changed | ForEach-Object { Copy-Item $_.FullName $backup }
                Log "Backed up $(@($changed).Count) changed config file(s) to $backup"
            }
        }
        Log 'Copying the application ...'
        Invoke-Robocopy (Join-Path $Payload 'app') $appDir @('/XF', '.env', '*.local.yaml', '*.local.json', '/XD', 'outputs', 'logs', 'labeled')
        Log 'Copying the Python runtime ...'
        Invoke-Robocopy (Join-Path $Payload 'python') (Join-Path $InstallDir 'python') @()
        foreach ($f in 'Start HBU Monitor.bat', 'Stop HBU Monitor.bat', 'VERSION.txt', 'LICENSES.md') {
            Copy-Item (Join-Path $Payload $f) $InstallDir -Force
        }
        Copy-Item (Join-Path $PSScriptRoot 'uninstall.ps1') $InstallDir -Force
    }

    # ------------------------------------------------------------------ virtual environment (offline)
    $basePy = Join-Path $InstallDir 'python\python.exe'
    $wheels = Join-Path $Payload 'wheelhouse'
    $lock = Join-Path $PSScriptRoot 'requirements-lock.txt'
    $venv = Join-Path $InstallDir 'venv'
    $healthy = $false
    if (Test-Path $venvPy) {
        $healthy = ((Invoke-Exe $venvPy @('-c', 'import sys; assert sys.version_info[:2] == (3, 12)') -ToLogOnly) -eq 0)
    }
    if (-not $healthy) {
        if (Test-Path $venv) { Log 'Rebuilding the virtual environment ...'; Remove-Item $venv -Recurse -Force }
        Log 'Creating the virtual environment ...'
        if ((Invoke-Exe $basePy @('-m', 'venv', $venv)) -ne 0) { Fail 'Creating the virtual environment failed.' }
    }
    $env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
    $env:PIP_NO_INPUT = '1'
    Log 'Installing packages from the bundled wheelhouse (offline, --no-index) ...'
    $pipArgs = @('-m', 'pip', 'install', '--no-index', '--find-links', $wheels, '--no-deps', '--no-compile', '--no-warn-script-location', '-r', $lock)
    if ((Invoke-Exe $venvPy $pipArgs -ToLogOnly) -ne 0) { Fail 'Installing the packages failed (see the log).' }
    foreach ($gui in 'opencv-python', 'opencv-contrib-python') {
        $probe = "import importlib.metadata as m, sys; sys.exit(0 if any(d.metadata['Name'].lower() == '$gui' for d in m.distributions()) else 1)"
        if ((Invoke-Exe $venvPy @('-c', $probe) -ToLogOnly) -eq 0) {
            Log "Removing $gui (only the headless OpenCV is used)"
            Invoke-Exe $venvPy @('-m', 'pip', 'uninstall', '-y', $gui) -ToLogOnly | Out-Null
        }
    }
    $site = & $venvPy -c "import sysconfig; print(sysconfig.get_paths()['purelib'])"
    Set-Content -Path (Join-Path $site 'hbu.pth') -Value (Join-Path $InstallDir 'app\src') -Encoding ASCII

    # ------------------------------------------------------------------ checks (offline)
    $env:YOLO_OFFLINE = '1'
    Push-Location (Join-Path $InstallDir 'app')
    Log 'Import check ...'
    $imports = "import torch, cv2, ultralytics, mediapipe, sklearn, streamlit, fastapi, hbu; print('imports OK')"
    if ((Invoke-Exe $venvPy @('-c', $imports)) -ne 0) { Pop-Location; Fail 'The import check failed.' }
    Log 'Self-check ...'
    $selfOk = ((Invoke-Exe $venvPy @('scripts\self_check.py')) -eq 0)
    Pop-Location
    if (-not $selfOk) { Fail 'The self-check failed (see the log).' }

    # ------------------------------------------------------------------ shortcuts and Apps & features entry
    $pyw = Join-Path $venv 'Scripts\pythonw.exe'
    $appWd = Join-Path $InstallDir 'app'
    $icon = "$env:SystemRoot\System32\shell32.dll,22"
    if (-not $NoShortcuts) {
        Log 'Creating shortcuts ...'
        $desktop = [Environment]::GetFolderPath('Desktop')
        New-Shortcut (Join-Path $desktop 'HBU Fall Monitor.lnk') $pyw '-m hbu.app.launcher' $appWd $icon 'Start HBU Fall Monitor'
        $menu = Join-Path ([Environment]::GetFolderPath('Programs')) 'HBU Fall Monitor'
        New-Item -ItemType Directory -Force $menu | Out-Null
        New-Shortcut (Join-Path $menu 'HBU Fall Monitor.lnk') $pyw '-m hbu.app.launcher' $appWd $icon 'Start HBU Fall Monitor'
        New-Shortcut (Join-Path $menu 'Stop HBU Monitor.lnk') (Join-Path $venv 'Scripts\python.exe') '-m hbu.app.launcher --stop' $appWd "$env:SystemRoot\System32\shell32.dll,27" 'Stop HBU Fall Monitor'
        New-Shortcut (Join-Path $menu 'HBU guides.lnk') (Join-Path $appWd 'docs\client') '' $appWd '' 'Quick start, user guide, troubleshooting'
        New-Shortcut (Join-Path $menu 'Uninstall HBU.lnk') 'powershell.exe' ("-NoProfile -ExecutionPolicy Bypass -File `"{0}`"" -f (Join-Path $InstallDir 'uninstall.ps1')) $InstallDir '' 'Uninstall HBU Fall Monitor'
        $key = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\HBUFallMonitor'
        New-Item -Path $key -Force | Out-Null
        $size = [int]((Get-ChildItem $InstallDir -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum / 1KB)
        $props = @{
            DisplayName = 'HBU Fall Monitor'; DisplayVersion = "$Version"; Publisher = 'HBU'; InstallLocation = $InstallDir
            UninstallString = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $InstallDir 'uninstall.ps1')`""
            QuietUninstallString = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $InstallDir 'uninstall.ps1')`" -Silent"
            DisplayIcon = $icon
        }
        foreach ($k in $props.Keys) { Set-ItemProperty -Path $key -Name $k -Value $props[$k] }
        Set-ItemProperty -Path $key -Name 'EstimatedSize' -Value $size -Type DWord
        Set-ItemProperty -Path $key -Name 'NoModify' -Value 1 -Type DWord
        Set-ItemProperty -Path $key -Name 'NoRepair' -Value 1 -Type DWord
    }
    @{ version = "$Version"; installed = (Get-Date -Format 's'); portable = [bool]$Portable } | ConvertTo-Json |
        Set-Content (Join-Path $InstallDir 'install_info.json') -Encoding UTF8
    Log "Installed. Log: $LogFile"

    if (-not $Silent -and -not $NoLaunch) {
        Log 'Starting HBU Fall Monitor (the browser opens at http://localhost:8000/app/) ...'
        Start-Process -FilePath $pyw -ArgumentList '-m hbu.app.launcher' -WorkingDirectory $appWd
    }
    exit 0
} catch {
    Fail ($_ | Out-String)
}
