# One command: download real-world data -> build the 3D city in Blender -> export + render.
#   powershell -ExecutionPolicy Bypass -File run_all.ps1
#   powershell -ExecutionPolicy Bypass -File run_all.ps1 -Lat 18.99 -Lon 75.75 -Size 1000   # any other place / size
param(
    [double]$Lat = 18.9900894,     # Shri Chhatrapati Shivaji Maharaj statue, Beed
    [double]$Lon = 75.7531415,
    [double]$Size = 500,
    [string]$Venv = "$env:LOCALAPPDATA\blender-city-tools\venv",
    [string]$Blender = "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe",
    [switch]$Refresh,
    [switch]$Open
)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$py = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "First run: creating Python tools environment in $Venv ..."
    python -m venv $Venv
    & $py -m pip install --quiet --upgrade pip
    & $py -m pip install --quiet -r (Join-Path $root "scripts\requirements.txt")
}
$t = Get-Date
$fetchArgs = @((Join-Path $root "scripts\fetch_data.py"), "--lat", $Lat, "--lon", $Lon, "--size", $Size)
if ($Refresh) { $fetchArgs += "--refresh" }
& $py @fetchArgs
if ($LASTEXITCODE -ne 0) { throw "fetch_data.py failed" }
& $Blender -b --factory-startup -P (Join-Path $root "scripts\build_city.py")
if ($LASTEXITCODE -ne 0) { throw "build_city.py failed" }
Write-Host ("Total: {0:N0} s  ->  output\" -f ((Get-Date) - $t).TotalSeconds)
if ($Open) { Start-Process $Blender (Join-Path $root "output\beed_shivaji_chowk_500m.blend") }
