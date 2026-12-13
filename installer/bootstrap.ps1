# Unpacks payload.zip (next to this script, in the setup's temporary folder) and runs install.ps1
# with the same options (e.g. -Silent -InstallDir C:\Test\HBU).
param(
    [string]$InstallDir,
    [switch]$Silent,
    [switch]$NoLaunch,
    [switch]$NoShortcuts
)
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$dest = Join-Path $env:TEMP ("HBU_payload_" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
Write-Host 'HBU Fall Monitor setup: unpacking (about 1 minute) ...'
Add-Type -AssemblyName System.IO.Compression.FileSystem
[IO.Compression.ZipFile]::ExtractToDirectory((Join-Path $here 'payload.zip'), $dest)
$code = 1
try {
    & (Join-Path $dest 'HBU\installer\install.ps1') @PSBoundParameters
    $code = $LASTEXITCODE
} finally {
    Remove-Item $dest -Recurse -Force -ErrorAction SilentlyContinue
}
exit $code
