<#
.SYNOPSIS
  Verifies dist\HBU_Setup.exe on this PC: silent install into a temp folder with network
  access blocked for the installer and the app (dead proxy + pip --no-index), self-check,
  repair keeps the user's files, accelerated fall demo (alarm, alert log, snapshot),
  launcher/watchdog, then a clean uninstall. Writes dist\verify_report.txt.

  The machine's network is not physically disconnected: every HTTP(S) request of the
  installer and the app goes to a dead proxy (127.0.0.1:9), and pip runs with --no-index.
#>
param([string]$Setup = (Join-Path $PSScriptRoot '..\dist\HBU_Setup.exe'), [switch]$KeepInstall)
$ErrorActionPreference = 'Continue'  # native tools write warnings to stderr; results are checked explicitly
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Dev = Join-Path $Root '.venv\Scripts\python.exe'
$Work = Join-Path $env:TEMP ("HBU_verify_" + (Get-Date -Format 'yyyyMMdd_HHmmss'))
$Dir = Join-Path $Work 'HBU'
$Report = New-Object System.Collections.Generic.List[string]
function Add-Result([string]$m, [bool]$ok = $true) { $line = ("{0} {1}" -f ($(if ($ok) { 'PASS' } else { 'FAIL' }), $m)); $Report.Add($line); Write-Host $line }
New-Item -ItemType Directory -Force $Work | Out-Null
if ($Dir -match ' ') { throw "the test folder must not contain spaces: $Dir" }
# A real installation on this PC owns the shortcut and Apps & features names: never touch them.
$RealInstall = (Test-Path (Join-Path $env:LOCALAPPDATA 'HBU\install_info.json')) -or (Test-Path 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\HBUFallMonitor')
$ShortcutFlag = if ($RealInstall) { '-NoShortcuts' } else { '' }
$shell = New-Object -ComObject WScript.Shell
$deskLnk = Join-Path ([Environment]::GetFolderPath('Desktop')) 'HBU Fall Monitor.lnk'
$realTarget = if (Test-Path $deskLnk) { $shell.CreateShortcut($deskLnk).TargetPath } else { $null }
function Start-NoWindow([string]$exe, [string[]]$exeArgs) {
    # No console window at all: on Windows 11 a new console opens as a (visible) Windows Terminal
    # tab even when "hidden" is asked for, and closing that window kills the process inside.
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $exe
    $psi.Arguments = ($exeArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    return [System.Diagnostics.Process]::Start($psi)
}
function Invoke-Setup {
    # Unpack HBU_Setup.exe (IExpress /Q /T:<dir> /C: extract only, a GUI step without a console) and run
    # its setup.cmd inside this script's own (invisible) console, exactly as /Q /C:"setup.cmd ..." would.
    $script:setupRun = 1 + [int]$script:setupRun
    $outFile = Join-Path $Work ("setup_{0}.txt" -f $script:setupRun)
    $x = Join-Path $Work ("unpacked_{0}" -f $script:setupRun)
    $u = Start-Process -FilePath $Setup -ArgumentList '/Q', "/T:$x", '/C' -Wait -PassThru
    if ($u.ExitCode -ne 0 -or -not (Test-Path (Join-Path $x 'setup.cmd'))) {
        Write-Host "unpack exit $($u.ExitCode): retrying once after 30 s (antivirus scan?)"
        $script:retries = 1 + [int]$script:retries
        Start-Sleep -Seconds 30
        $u = Start-Process -FilePath $Setup -ArgumentList '/Q', "/T:$x", '/C' -Wait -PassThru
    }
    & cmd.exe /c "`"$x\setup.cmd`" -Silent $ShortcutFlag -InstallDir $Dir > `"$outFile`" 2>&1"
    $code = $LASTEXITCODE
    Remove-Item $x -Recurse -Force -ErrorAction SilentlyContinue
    return [pscustomobject]@{ ExitCode = $code; UnpackExit = $u.ExitCode }
}
# offline for every child process
$env:HTTP_PROXY = 'http://127.0.0.1:9'; $env:HTTPS_PROXY = 'http://127.0.0.1:9'; $env:ALL_PROXY = 'http://127.0.0.1:9'
$env:NO_PROXY = '127.0.0.1,localhost'; $env:PIP_NO_INDEX = '1'

# 1. silent install (no shortcuts on the real Desktop? -> they are created and removed again by the uninstall)
$t = Get-Date
$p = Invoke-Setup
$mins = [math]::Round(((Get-Date) - $t).TotalMinutes, 1)
$log = Get-ChildItem (Join-Path $Dir 'logs') -Filter 'install_*.log' -ErrorAction SilentlyContinue | Select-Object -Last 1
Add-Result "silent install exit $($p.ExitCode) in $mins min into $Dir" ($p.ExitCode -eq 0)
$logText = if ($log) { Get-Content $log.FullName -Raw } else { '' }
Add-Result 'self-check passed during install' ($logText -match 'SELF-CHECK PASSED')
Add-Result 'pip used --no-index (offline wheelhouse)' ($logText -notmatch 'Downloading|https://')
$py = Join-Path $Dir 'venv\Scripts\python.exe'
$gui = & $py -c "import importlib.metadata as m; print(any((d.metadata['Name'] or '').lower() in ('opencv-python', 'opencv-contrib-python') for d in m.distributions()))"
Add-Result 'GUI OpenCV absent' ($gui -eq 'False')
if ($RealInstall) { $Report.Add('SKIP shortcuts and Apps & features entry (a real installation exists on this PC: -NoShortcuts used)') } else {
Add-Result 'Desktop and Start Menu shortcuts' ((Test-Path (Join-Path ([Environment]::GetFolderPath('Desktop')) 'HBU Fall Monitor.lnk')) -and
    (Test-Path (Join-Path ([Environment]::GetFolderPath('Programs')) 'HBU Fall Monitor\HBU Fall Monitor.lnk')))
Add-Result 'Apps & features entry' (Test-Path 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\HBUFallMonitor')
}

# 1b. the exe's own launch path (/Q /C:<command>) runs a command in its unpack folder (a console may flash)
$probe = Join-Path $Work 'launch_probe.txt'
Start-Process -FilePath $Setup -ArgumentList "/Q /C:`"cmd.exe /c dir /b > $probe`"" -Wait | Out-Null
Add-Result 'HBU_Setup.exe launch path runs its command (setup.cmd present)' ((Test-Path $probe) -and (Select-String $probe -Pattern '^setup\.cmd$' -Quiet))

# 2. repair keeps .env, local settings and logs
$app = Join-Path $Dir 'app'
@('# verify run', 'HBU_API_PORT=8000') | Set-Content (Join-Path $app '.env') -Encoding ASCII
"alerts:`n  person_name: Verify Person`n" | Set-Content (Join-Path $app 'configs\safety.local.yaml') -Encoding ASCII
$envHash = (Get-FileHash (Join-Path $app '.env')).Hash
$t = Get-Date
$p = Invoke-Setup
Add-Result ("repair re-install exit {0} in {1} min" -f $p.ExitCode, [math]::Round(((Get-Date) - $t).TotalMinutes, 1)) ($p.ExitCode -eq 0)
Add-Result 'repair kept .env and configs\safety.local.yaml' (((Get-FileHash (Join-Path $app '.env')).Hash -eq $envHash) -and
    (Select-String (Join-Path $app 'configs\safety.local.yaml') -Pattern 'Verify Person' -Quiet))
Add-Result 'repair kept the install logs' (@(Get-ChildItem (Join-Path $Dir 'logs') -Filter 'install_*.log').Count -ge 2)

# 3. accelerated fall demo: alarm, alert log entry, one snapshot (HBU sends no email)
Push-Location $app
$demo = & $py scripts\live_monitor.py --source data\samples\falls\fall_no_recovery.json --time-scale 10 --port 8011 --duration 60 --no-sound 2>&1 | Out-String
$demo | Set-Content (Join-Path $Work 'demo.txt') -Encoding UTF8
Pop-Location
$alertLog = Join-Path $app 'outputs\alerts\alerts.jsonl'
$recs = @(if (Test-Path $alertLog) { Get-Content $alertLog | ForEach-Object { $_ | ConvertFrom-Json } })
$kinds = ($recs | ForEach-Object { $_.kind }) -join ', '
$alarms = @($recs | Where-Object { $_.kind -eq 'alarm' }).Count
$incidents = @($recs | ForEach-Object { $_.incident_id } | Select-Object -Unique).Count
# a slow PC can run the accelerated demo past the 10-minute "still down" reminder: that is correct
$okKinds = -not ($recs | Where-Object { $_.kind -notin @('alarm', 'still_down') })
Add-Result ("accelerated fall demo reached ALARM; alert log: {0}" -f $kinds) (($demo -match 'state\s+ALARM') -and ($alarms -eq 1) -and ($incidents -eq 1) -and $okKinds)
Add-Result 'exactly one alarm written to the alert log (one incident, no duplicate escalation)' (($alarms -eq 1) -and ($incidents -eq 1))
Add-Result 'one alarm snapshot saved' (@(Get-ChildItem (Join-Path $app 'outputs\alerts\snapshots') -Filter *.jpg -ErrorAction SilentlyContinue).Count -ge 1)
Add-Result 'no email outbox created' (-not (Test-Path (Join-Path $app 'outputs\alerts\outbox')))

# 4. launcher and watchdog (API on 8000, or 8100 when a real installation uses it; it also serves the client)
$apiPort = 8000
if (Get-NetTCPConnection -State Listen -LocalPort 8000 -ErrorAction SilentlyContinue) { $apiPort = 8100 }
if (Get-NetTCPConnection -State Listen -LocalPort $apiPort -ErrorAction SilentlyContinue) { Add-Result "launcher test: port $apiPort also in use" $false } else {
    $env:HBU_API_PORT = "$apiPort"
    $pyw = Join-Path $Dir 'venv\Scripts\pythonw.exe'
    $l = Start-Process -FilePath $pyw -ArgumentList '-m', 'hbu.app.launcher', '--no-browser', '--duration', '150' -WorkingDirectory $app -PassThru
    $up = $false
    foreach ($i in 1..90) { Start-Sleep 2; try { if ((Invoke-WebRequest "http://127.0.0.1:$apiPort/health" -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200) { $up = $true; break } } catch {} }
    Add-Result "launcher started the API (127.0.0.1:$apiPort)" $up
    $page = $null; try { $page = Invoke-WebRequest "http://127.0.0.1:$apiPort/app/" -UseBasicParsing -TimeoutSec 5 } catch {}
    $asset = if ($page -and $page.Content -match 'src="(/app/assets/[^"]+\.js)"') { try { (Invoke-WebRequest "http://127.0.0.1:$apiPort$($Matches[1])" -UseBasicParsing -TimeoutSec 5).StatusCode } catch { 0 } } else { 0 }
    Add-Result 'the React client is served at /app/ (page and script)' ($up -and $page -and $page.StatusCode -eq 200 -and $page.Content -match 'id="root"' -and $asset -eq 200)
    $listen = Get-NetTCPConnection -State Listen -LocalPort $apiPort -ErrorAction SilentlyContinue
    Add-Result 'services listen on 127.0.0.1 only' ($up -and -not ($listen | Where-Object { $_.LocalAddress -ne '127.0.0.1' }))
    $api = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'uvicorn' -and $_.CommandLine -match "--port $apiPort" -and $_.ExecutablePath -like "$Dir*" }
    if ($api) {
        Stop-Process -Id $api[0].ProcessId -Force
        $back = $false
        foreach ($i in 1..40) { Start-Sleep 2; try { if ((Invoke-WebRequest "http://127.0.0.1:$apiPort/health" -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200) { $back = $true; break } } catch {} }
        Add-Result 'watchdog restarted the API after it was killed' $back
    } else { Add-Result 'watchdog test: API process of the test copy not found' $false }
    Push-Location $app; & $py -m hbu.app.launcher --stop | Out-Null; Pop-Location
    Start-Sleep 3
    if (-not $l.HasExited) { Stop-Process -Id $l.Id -Force -ErrorAction SilentlyContinue }
    Remove-Item Env:HBU_API_PORT -ErrorAction SilentlyContinue
}
# 5. uninstall
if (-not $KeepInstall) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Dir 'uninstall.ps1') -Silent -RemoveData
    $code = $LASTEXITCODE
    Start-Sleep -Seconds 8
    Add-Result "uninstall exit $code; folder removed" (($code -eq 0) -and -not (Test-Path $Dir))
    if ($RealInstall) { Add-Result 'real installation''s shortcuts untouched' ((Test-Path $deskLnk) -and ($shell.CreateShortcut($deskLnk).TargetPath -eq $realTarget)) } else {
Add-Result 'shortcuts and Apps & features entry removed' (-not (Test-Path (Join-Path ([Environment]::GetFolderPath('Desktop')) 'HBU Fall Monitor.lnk')) -and
        -not (Test-Path (Join-Path ([Environment]::GetFolderPath('Programs')) 'HBU Fall Monitor')) -and
        -not (Test-Path 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\HBUFallMonitor'))
}
}
$Report.Add("INFO setup retries after an aborted start: $([int]$script:retries)")
$Report | Set-Content (Join-Path $Root 'dist\verify_report.txt') -Encoding UTF8
Write-Host "work folder (setup and demo output): $Work"
if ($Report -match '^FAIL') { exit 1 }