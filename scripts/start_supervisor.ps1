$ErrorActionPreference = 'Stop'
$projectPath = Split-Path -Parent $PSScriptRoot
$workspacePath = Split-Path -Parent $projectPath
$stateFile = Join-Path $projectPath 'runs\local_yolo11s_img1280_4h_20261012\supervisor_status.json'
if (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $stateFile) 'STOP_REQUESTED')) {
    Write-Output 'Lượt local đã được người dùng dừng; không khởi động supervisor.'
    return
}
if (Test-Path -LiteralPath $stateFile) {
    $state = Get-Content -LiteralPath $stateFile -Raw | ConvertFrom-Json
    if (Get-Process -Id $state.pid -ErrorAction SilentlyContinue) {
        Write-Output "Supervisor đang chạy: PID $($state.pid)"
        return
    }
}
$localPython = Join-Path $projectPath '.venv\Scripts\python.exe'
if (Test-Path -LiteralPath 'C:\Python314\python.exe') { $localPython = 'C:\Python314\python.exe' }
$scriptPath = Join-Path $projectPath 'scripts\supervise_local.py'
$configPath = Join-Path $projectPath 'configs\local_4h.json'
$commandLine = '"{0}" -u "{1}" --config "{2}"' -f $localPython,$scriptPath,$configPath
$startupInfo = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}
$created = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine=$commandLine
    CurrentDirectory=$workspacePath
    ProcessStartupInformation=$startupInfo
}
if ($created.ReturnValue -ne 0) { throw "Không khởi động được supervisor: $($created.ReturnValue)" }
Write-Output "Đã khởi động supervisor: PID $($created.ProcessId)"
