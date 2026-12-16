param([string]$Python = "python")

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    & $Python -m pip install -e ".[dev]"
    if ($LASTEXITCODE) { throw "Dependency installation failed" }
    & $Python -m PyInstaller --noconfirm --clean --onedir `
        --name RIDFusionBackend `
        --console `
        --collect-submodules rid_fusion `
        packaging/backend_entry.py
    if ($LASTEXITCODE) { throw "Backend build failed" }
    & .\dist\RIDFusionBackend\RIDFusionBackend.exe selftest
    if ($LASTEXITCODE) { throw "Packaged backend self-test failed" }
    Write-Host "Backend created at dist/RIDFusionBackend/"
}
finally {
    Pop-Location
}
