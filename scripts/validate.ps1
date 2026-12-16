param([string]$Python = "python")

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    & $Python -m compileall -q rid_fusion
    if ($LASTEXITCODE) { throw "Compilation failed" }
    & $Python -m ruff check .
    if ($LASTEXITCODE) { throw "Lint failed" }
    & $Python -m ruff format --check .
    if ($LASTEXITCODE) { throw "Formatting failed" }
    & $Python -m pytest
    if ($LASTEXITCODE) { throw "Tests failed" }
    & $Python scripts/benchmark.py --check
    if ($LASTEXITCODE) { throw "Chart verification failed" }
    & $Python -m rid_fusion.desktop_api selftest
    if ($LASTEXITCODE) { throw "Backend self-test failed" }
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File desktop/Run-RIDFusion.ps1 -ValidateOnly
    if ($LASTEXITCODE) { throw "Desktop validation failed" }
}
finally {
    Pop-Location
}
