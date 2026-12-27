param(
    [string]$BasePython = 'D:\Anacona\envs\project_novel\python.exe'
)
$ErrorActionPreference = 'Stop'
$projectPath = Split-Path -Parent $PSScriptRoot
$localPython = Join-Path $projectPath '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $BasePython)) {
    throw 'Không tìm thấy BasePython. Truyền đường dẫn Python có PyTorch CUDA bằng -BasePython.'
}
if (-not (Test-Path -LiteralPath $localPython)) {
    & $BasePython -m venv --system-site-packages (Join-Path $projectPath '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Tạo môi trường local thất bại' }
}
& $localPython -m pip install -r (Join-Path $projectPath 'requirements-local.txt')
if ($LASTEXITCODE -ne 0) { throw 'Cài dependencies thất bại' }
& $localPython -m ipykernel install --user --name cvfootball-gpt --display-name 'CV Football GPT (CUDA local)'
if ($LASTEXITCODE -ne 0) { throw 'Đăng ký kernel thất bại' }
& $localPython -c "import torch,ultralytics; print(torch.__version__,ultralytics.__version__,torch.cuda.is_available()); assert torch.cuda.is_available()"
if ($LASTEXITCODE -ne 0) { throw 'Môi trường chưa có CUDA hoạt động; không chuyển train sang CPU tự động' }
