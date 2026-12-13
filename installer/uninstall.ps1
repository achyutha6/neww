<#
.SYNOPSIS
  Uninstalls HBU Fall Monitor for the current user.

.DESCRIPTION
  Stops the monitor, removes the shortcuts (Desktop, Start Menu, auto-start), the Apps &
  features entry, the application, the Python runtime and the virtual environment.
  Asks first whether to delete the logs, the alert history (alert log and snapshots) and the
  settings (.env and your local settings). Kept files stay in the
  install folder.

.PARAMETER Silent      No questions (keeps the data unless -RemoveData).
.PARAMETER RemoveData  Also delete logs, alert history and settings.
#>
param([switch]$Silent, [switch]$RemoveData)
$ErrorActionPreference = 'Continue'
$InstallDir = $PSScriptRoot
if (-not (Test-Path (Join-Path $InstallDir 'install_info.json')) -or -not (Test-Path (Join-Path $InstallDir 'app\src\hbu'))) {
    Write-Error "$InstallDir is not an HBU installation (install_info.json missing): nothing was removed."
    exit 1
}

$removeData = [bool]$RemoveData
if (-not $Silent) {
    Add-Type -AssemblyName System.Windows.Forms
    $go = [System.Windows.Forms.MessageBox]::Show('Uninstall HBU Fall Monitor?', 'HBU Fall Monitor', 'YesNo', 'Question')
    if ($go -ne 'Yes') { exit 0 }
    $answer = [System.Windows.Forms.MessageBox]::Show(
        "Also delete the logs, the alert history (alert log and snapshots) and your settings (.env, local settings)?`n`nYes = delete everything.`nNo = keep them in $InstallDir",
        'HBU Fall Monitor', 'YesNo', 'Question')
    $removeData = ($answer -eq 'Yes')
}

# stop the monitor
$venvPy = Join-Path $InstallDir 'venv\Scripts\python.exe'
if (Test-Path $venvPy) {
    Push-Location (Join-Path $InstallDir 'app')
    & $venvPy -m hbu.app.launcher --stop 2>&1 | Out-Null
    Pop-Location
    Start-Sleep -Seconds 2
}
Get-CimInstance Win32_Process -Filter "Name like 'python%'" -ErrorAction SilentlyContinue |
    Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($InstallDir, 'OrdinalIgnoreCase') } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

# shortcuts, auto-start, Apps & features entry: only those that belong to THIS installation
# (another copy, e.g. a test install, may own the same names)
$shell = New-Object -ComObject WScript.Shell
function Test-Ours([string]$lnk) {
    if (-not (Test-Path $lnk)) { return $false }
    $s = $shell.CreateShortcut($lnk)
    return ("$($s.TargetPath) $($s.Arguments) $($s.WorkingDirectory)").IndexOf($InstallDir, [StringComparison]::OrdinalIgnoreCase) -ge 0
}
foreach ($lnk in (Join-Path ([Environment]::GetFolderPath('Desktop')) 'HBU Fall Monitor.lnk'),
                 (Join-Path ([Environment]::GetFolderPath('Startup')) 'HBU Fall Monitor.lnk')) {
    if (Test-Ours $lnk) { Remove-Item $lnk -ErrorAction SilentlyContinue }
}
$menu = Join-Path ([Environment]::GetFolderPath('Programs')) 'HBU Fall Monitor'
if (Test-Ours (Join-Path $menu 'HBU Fall Monitor.lnk')) { Remove-Item $menu -Recurse -Force -ErrorAction SilentlyContinue }
$key = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\HBUFallMonitor'
if ((Test-Path $key) -and ((Get-ItemProperty $key).InstallLocation -eq $InstallDir)) { Remove-Item $key -Recurse -ErrorAction SilentlyContinue }

# program files
foreach ($d in 'venv', 'python', 'backup') { Remove-Item (Join-Path $InstallDir $d) -Recurse -Force -ErrorAction SilentlyContinue }
$app = Join-Path $InstallDir 'app'
if ($removeData) {
    Remove-Item $app -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item (Join-Path $InstallDir 'logs') -Recurse -Force -ErrorAction SilentlyContinue
} elseif (Test-Path $app) {
    # keep: .env, configs\*.local.*, outputs (alert history); delete everything else in app\
    Get-ChildItem $app -Force | Where-Object { $_.Name -notin '.env', 'configs', 'outputs' } |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    $cfg = Join-Path $app 'configs'
    if (Test-Path $cfg) { Get-ChildItem $cfg -Recurse -File | Where-Object { $_.Name -notlike '*.local.*' } | Remove-Item -Force }
}
foreach ($f in 'Start HBU Monitor.bat', 'Stop HBU Monitor.bat', 'VERSION.txt', 'LICENSES.md', 'install_info.json') {
    Remove-Item (Join-Path $InstallDir $f) -ErrorAction SilentlyContinue
}
# this script last: delete it (and the folder if empty) after it has exited
$cmd = "ping -n 3 127.0.0.1 >nul & del /q `"$PSCommandPath`" & rd `"$InstallDir`" 2>nul"
if ($removeData) { $cmd = "ping -n 3 127.0.0.1 >nul & rd /s /q `"$InstallDir`"" }
$psi = New-Object System.Diagnostics.ProcessStartInfo('cmd.exe', "/c $cmd")
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $true  # no console window (Windows Terminal would show "hidden" ones)
[void][System.Diagnostics.Process]::Start($psi)
if (-not $Silent) {
    $kept = if ($removeData) { '' } else { "`n`nYour logs, alert history and settings were kept in $InstallDir" }
    [void][System.Windows.Forms.MessageBox]::Show("HBU Fall Monitor was uninstalled.$kept", 'HBU Fall Monitor')
}
exit 0
