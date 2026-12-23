$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $project '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { $pythonPath = 'python' }
Push-Location -LiteralPath $project
try {
    & $pythonPath -B -X utf8 -m repro check --forward
    if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
    & $pythonPath -B -X utf8 -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw 'Unit tests failed' }
    & $pythonPath -B -X utf8 -m repro plan --group pilot
    if ($LASTEXITCODE -ne 0) { throw 'Preview failed' }
} finally {
    Pop-Location
}

