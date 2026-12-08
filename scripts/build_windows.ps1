# Build standalone Windows executables for PENOISA (no Python or uv needed for end users!)
param(
    [switch]$PortableOnly,
    [switch]$FastFolderOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Version = (& .\.venv\Scripts\python.exe -c "import penoisa; print(penoisa.__version__)").Trim()
Write-Host "=== Building PENOISA v$Version for Windows x64 ===" -ForegroundColor Cyan

if (-not $PortableOnly) {
    Write-Host "[1/2] Building fast-launch folder distribution (dist\PENOISA\PENOISA.exe)..." -ForegroundColor Yellow
    $env:PENOISA_ONEFILE = "0"
    & .\.venv\Scripts\pyinstaller.exe --noconfirm --clean penoisa.spec
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller onedir build failed" }

    $ZipPath = Join-Path $RepoRoot "dist\PENOISA-v$Version-Windows-x64.zip"
    if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }
    Compress-Archive -Path (Join-Path $RepoRoot "dist\PENOISA") -DestinationPath $ZipPath -CompressionLevel Optimal
    $ZipMB = [math]::Round((Get-Item $ZipPath).Length / 1MB, 1)
    Write-Host "  -> Created $ZipPath ($ZipMB MB)" -ForegroundColor Green
}

if (-not $FastFolderOnly) {
    Write-Host "[2/2] Building single-file portable executable (dist\PENOISA-Portable.exe)..." -ForegroundColor Yellow
    $env:PENOISA_ONEFILE = "1"
    & .\.venv\Scripts\pyinstaller.exe --noconfirm --clean penoisa.spec
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller onefile build failed" }

    $PortableDest = Join-Path $RepoRoot "dist\PENOISA-v$Version-Portable.exe"
    Move-Item -Path (Join-Path $RepoRoot "dist\PENOISA-Portable.exe") -Destination $PortableDest -Force
    $ExeMB = [math]::Round((Get-Item $PortableDest).Length / 1MB, 1)
    Write-Host "  -> Created $PortableDest ($ExeMB MB)" -ForegroundColor Green
}

Write-Host "=== Build complete! ===" -ForegroundColor Cyan
