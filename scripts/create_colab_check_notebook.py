"""Generate a small, cloud-only Colab onboarding notebook without local dependencies."""
import ast
import json
from pathlib import Path

cells=[]
def md(source):
    cells.append(dict(cell_type='markdown',metadata={},source=source.splitlines(keepends=True)))
def code(source):
    ast.parse(source)
    cells.append(dict(cell_type='code',metadata={},source=source.splitlines(keepends=True),execution_count=None,outputs=[]))

md('''# CV Football — kiểm tra Google Colab

Notebook này kiểm tra GPU/RAM và kết nối Google Drive; chưa khởi động train.

1. Trên trang Colab, chọn **Tải sổ tay lên**, chọn file này.
2. Chọn **Thời gian chạy / Runtime → Thay đổi loại thời gian chạy / Change runtime type**.
3. Chọn **GPU** (T4 nếu được cấp), lưu, rồi bấm **Kết nối / Connect**.
4. Chạy lần lượt các ô bằng nút ▶ hoặc Shift+Enter.

Code chạy trên máy Linux của Google. Đường dẫn `E:/...` trên máy bạn và dashboard `127.0.0.1:8799` không phải runtime Colab.
GPU/quota Colab miễn phí thay đổi theo tài khoản và thời điểm; không bảo đảm đủ bốn giờ.
Nguồn: https://research.google.com/colaboratory/faq.html
''')
code('''import json, platform, shutil, subprocess
from pathlib import Path
import torch

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
result = subprocess.run(["nvidia-smi"], capture_output=True, text=True) if shutil.which("nvidia-smi") else None
print(result.stdout if result else "Chưa có nvidia-smi: kiểm tra lại runtime GPU.")
assert torch.cuda.is_available(), "Chưa được cấp GPU. Chọn Runtime → Change runtime type → GPU rồi kết nối lại."
gpu = torch.cuda.get_device_properties(0)
ram = {}
for line in Path("/proc/meminfo").read_text().splitlines():
    if line.startswith(("MemTotal:", "MemAvailable:")):
        key, value, _ = line.split()
        ram[key.rstrip(":")] = round(int(value)/1024**2, 2)
disk = shutil.disk_usage("/content")
info = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
            gpu=gpu.name, vram_gib=round(gpu.total_memory/1024**3, 2), ram_gib=ram,
            disk_free_gib=round(disk.free/1024**3, 2))
print(json.dumps(info, indent=2))
''')
md('''## Thử một phép tính nhỏ trên GPU

Ô này xác nhận CUDA tính toán được. Không dùng dữ liệu bóng đá và không phải benchmark tốc độ train.
''')
code('''x = torch.randn(512, 512, device="cuda")
y = x @ x.T
torch.cuda.synchronize()
assert torch.isfinite(y).all().item()
print("CUDA hoạt động:", y.device, tuple(y.shape))
del x, y
torch.cuda.empty_cache()
''')
md('''## Kết nối Drive để lưu checkpoint (tùy chọn ở bước kiểm tra)

Chạy ô này và cấp quyền bằng tài khoản Drive của bạn. Nó tạo thư mục riêng `CVFootball_GPT`, chỉ ghi một file thông tin GPU.
Khi train thật, lưu checkpoint vào Drive sau mỗi epoch. Dữ liệu trong `/content` có thể mất khi runtime bị xóa.

Để chuyển dataset: tải nguyên `train.zip` và `test.zip` trong `data/SoccerNet/tracking` lên Drive. Notebook chép hai archive vào `/content` để chuẩn bị chuyển đổi nhãn YOLO.
Notebook train local hiện tại có đường dẫn Windows và cách chạy tiến trình nền riêng cho Windows; cần notebook Colab phù hợp trước khi train.
''')
code('''from google.colab import drive
drive.mount("/content/drive")
drive_root = Path("/content/drive/MyDrive/CVFootball_GPT")
drive_root.mkdir(parents=True, exist_ok=True)
(drive_root / "colab_gpu_check.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print("Đã lưu:", drive_root / "colab_gpu_check.json")
''')
md('''## Nhận dataset từ Drive

Trên máy tính, mở drive.google.com, tạo thư mục `CVFootball_GPT/data` trong **Drive của tôi**.
Tải nguyên hai file `data/SoccerNet/tracking/train.zip` (9,58 GB) và `test.zip` (8,71 GB) vào đó.
Chờ Drive báo cả hai file đã tải lên hoàn tất rồi chạy ô dưới.

Hai file là dataset SoccerNet gốc, gồm ảnh và nhãn MOT. Chưa phải cấu trúc YOLO; notebook train cần bước chuyển đổi nhãn và chọn split.
Ô dưới chỉ chép archive vào runtime, không giải nén toàn bộ hay chạy train.
''')
code('''import zipfile

source_folder = drive_root / "data"
expected_sizes = {"train.zip": 9575523385, "test.zip": 8711601474}
target = Path("/content/CVFootball_W1_notebook/data/SoccerNet/tracking")
target.mkdir(parents=True, exist_ok=True)
for name, size in expected_sizes.items():
    source = source_folder / name
    assert source.exists(), f"Chưa thấy {source}; tải đúng thư mục và chờ hoàn tất."
    assert source.stat().st_size == size, f"{name} khác kích thước file gốc; kiểm tra upload."
needed = sum(size for name, size in expected_sizes.items()
             if not (target/name).exists() or (target/name).stat().st_size != size)
assert shutil.disk_usage("/content").free > needed + 512*1024**2, "Đĩa runtime chưa đủ chỗ để chép archive."
for name, size in expected_sizes.items():
    source, local = source_folder/name, target/name
    if not local.exists() or local.stat().st_size != size:
        print("Đang chép", name, "từ Drive vào runtime...", flush=True)
        staged = local.with_suffix(".zip.part")
        shutil.copyfile(source, staged)
        assert staged.stat().st_size == size
        staged.replace(local)
    with zipfile.ZipFile(local) as packed:
        sequences = sum(p.endswith("/seqinfo.ini") for p in packed.namelist())
    print(name, "sẵn sàng;", sequences, "sequence")
print("Archive gốc đã sẵn sàng:", target)
print("Tiếp theo: chuyển nhãn SoccerNet sang YOLO trong notebook train.")
''')
md('''## Bước tiếp theo cho project

Giữ lại output tên GPU, VRAM và RAM ở ô đầu. Chọn rõ **train mới từ COCO** hoặc **tiếp từ last.pt của local** trước khi tạo lượt train Colab.

Lượt local đã dừng theo yêu cầu: có 5 epoch đã lưu, best.pt và last.pt còn nguyên. Để tiếp tục cần mang checkpoint, dataset và cấu hình tương ứng lên Colab; tải riêng notebook không mang theo dữ liệu trên máy.

Khi thử xong, chọn Runtime → Disconnect and delete runtime để trả lại tài nguyên. Không dùng thủ thuật chống timeout.
''')
notebook=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={
    'kernelspec':{'name':'python3','display_name':'Python 3'},
    'language_info':{'name':'python'},'colab':{'name':'02_colab_kiem_tra_gpu.ipynb','provenance':[]}})
for index,cell in enumerate(cells):cell['id']=f'colab-check-{index:02d}'
target=Path(__file__).resolve().parents[1]/'notebooks/02_colab_kiem_tra_gpu.ipynb'
target.write_text(json.dumps(notebook,ensure_ascii=False,indent=2),encoding='utf-8')
print(target)
