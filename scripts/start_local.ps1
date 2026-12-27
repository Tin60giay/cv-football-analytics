$ErrorActionPreference = 'Stop'
$projectPath = Split-Path -Parent $PSScriptRoot
$workspacePath = Split-Path -Parent $projectPath
$localPython = Join-Path $projectPath '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $localPython)) { throw 'Chạy setup_local.ps1 trước' }
$env:PYTHONPATH = Join-Path $projectPath 'src'
$env:PYTHONUTF8 = '1'
$env:YOLO_AUTOINSTALL = 'False'
Push-Location $workspacePath
try {
    & $localPython -c "from pathlib import Path; from cvfootball.control import launch; import json; print(json.dumps(launch(Path('project_GPT/configs/local_4h.json')),indent=2))"
    if ($LASTEXITCODE -ne 0) { throw 'Không khởi động được job; kiểm tra log' }
    & (Join-Path $PSScriptRoot 'start_supervisor.ps1')
}
finally { Pop-Location }
