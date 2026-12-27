from pathlib import Path
import nbformat as nb

project = Path(__file__).resolve().parents[1]
cells=[]
def markdown(s):cells.append(nb.v4.new_markdown_cell(s))
def code(s):cells.append(nb.v4.new_code_cell(s))

markdown("""# CV Football GPT · Local 4 giờ · RTX 4060

Notebook mới chạy trên máy local, không phụ thuộc Kaggle. **Run All** kiểm tra môi trường và khởi động job nền; job tiếp tục train khi đóng notebook. Chạy lại Run All sẽ hiển thị job hiện có, không tạo thêm lượt train cùng run ID.

**Chọn kernel `CV Football GPT (CUDA local)`**. Main training có ngân sách tối đa **4 giờ**, chưa gồm chuẩn bị dữ liệu, smoke test và đánh giá sau train. Máy được giữ thức trong thời gian worker chạy; màn hình vẫn có thể tắt.

- Fresh initialization từ **YOLO11s COCO**, ảnh 1280, batch tổng 4 (smoke có thể chọn 2 nếu OOM).
- Train trận 4/6/7/11; val trận 9; trận 8 là **regression đã dùng trước đây**, không phải test mới chưa xem.
- Chọn checkpoint và ngưỡng trên val; lưu raw detection trước tracker.
- BoT-SORT + bù camera, team từ crop sạch, bóng có trạng thái observed/predicted/missing, video elip.
- Lưu version, seed, SHA256, class mapping, CSV và lỗi; lỗi không được biến thành thông báo train thành công.

**Bảng tiến độ trực tiếp:** [mở progress local](http://127.0.0.1:8799/), tự cập nhật mỗi 3 giây.
**Thư mục video:** `project_GPT/videos/local_yolo11s_img1280_4h_20261012/`.
Supervisor local tự đưa video đã render xong vào đây và thử lại phần test nếu phần test thất bại. Train/test không gọi API Codex/OpenAI, nên không phụ thuộc hạn mức chat.

Không hiển thị tốc độ/mét khi chưa calibration. ReID chuyên bóng đá và PRT-Track là nhánh thử tiếp, chưa được tuyên bố có trong baseline này.
""")
code("""from pathlib import Path
import sys, json, os

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
             if (p / 'project_GPT/configs/local_4h.json').exists()), None)
if ROOT is None:
    raise FileNotFoundError('Mở notebook từ workspace CVFootball_W1_notebook')
sys.path.insert(0, str(ROOT / 'project_GPT/src'))
os.environ['YOLO_AUTOINSTALL'] = 'False'
from cvfootball.control import launch, status, request_stop
CONFIG_PATH = ROOT / 'project_GPT/configs/local_4h.json'
CONFIG = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
RUN = ROOT / 'project_GPT/runs' / CONFIG['run_id']
print('Workspace:', ROOT)
print('Python:', sys.executable)
print('Run:', RUN)
print('Video:', ROOT / 'project_GPT/videos' / CONFIG['run_id'])
""")
markdown("""**1. Kiểm tra CUDA và cấu hình.** Nếu muốn một thử nghiệm mới, sửa config và đổi `run_id` trước khi khởi động. Không chỉnh config của job đang chạy. Thời gian của lần này là 4 giờ train chính; setup và post-evaluation được ghi riêng.""")
code("""import torch, ultralytics
from IPython.display import display, Markdown, Image, Video
import pandas as pd

assert torch.cuda.is_available(), 'Chọn kernel CV Football GPT (CUDA local), không dùng Python CPU'
assert ultralytics.__version__ == '8.4.174', 'Dùng môi trường đã kiểm tra: Ultralytics 8.4.174'
print('Torch:', torch.__version__, '| CUDA:', torch.version.cuda, '| GPU:', torch.cuda.get_device_name(0))
display(pd.DataFrame([{'tham_so': k, 'gia_tri': str(v)} for k,v in CONFIG.items()]))
""")
markdown("""**2. Khởi động.** Worker tự chuẩn bị dataset có cache theo split/sampling, chạy smoke ở đúng ảnh/batch, train và đánh giá. `best.pt`/`last.pt` lưu sau mỗi epoch. Mỗi run có thư mục riêng; không xóa output cũ. Thời gian và LR dùng budget của Ultralytics, early stopping được tắt cho lượt thử theo thời gian; 30 phút cuối chuyển sang ảnh không mosaic.""")
code("""receipt = launch(CONFIG_PATH)
print(json.dumps(receipt, indent=2, ensure_ascii=False))
print('Log:', RUN / 'worker.log')
""")
markdown("""**3. Trạng thái và tiến độ.** Chạy lại ô này để cập nhật. `completed` chỉ xuất hiện sau khi cả train, đánh giá và video đã xong. `failed` xem `error.txt`/`worker.log`; checkpoint vẫn ở thư mục train nếu epoch đã lưu.""")
code("""current = status(CONFIG_PATH)
print(json.dumps(current, indent=2, ensure_ascii=False))
csv = RUN / 'train/results.csv'
if csv.exists():
    curves = pd.read_csv(csv)
    curves.columns = curves.columns.str.strip()
    fields = [c for c in ['epoch', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)',
                          'metrics/precision(B)', 'metrics/recall(B)', 'train/box_loss', 'val/box_loss']
              if c in curves]
    display(curves[fields].tail(10))
log = RUN / 'worker.log'
if log.exists():
    print(log.read_text(encoding='utf-8', errors='replace')[-2500:])
""")
markdown("""**4. Xem đường cong.** Main run chưa xong vẫn có thể mở results.csv và checkpoint. Phần train loss giảm nhưng val đứng không đủ để kết luận cần train lâu hơn.""")
code("""import matplotlib.pyplot as plt
if csv.exists():
    curves = pd.read_csv(csv); curves.columns = curves.columns.str.strip()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for axis, keys, title in zip(axes,
        [['train/box_loss','val/box_loss'],['train/cls_loss','val/cls_loss'],
         ['metrics/mAP50(B)','metrics/mAP50-95(B)']],
        ['Box loss','Classification loss','Validation AP']):
        for key in keys:
            if key in curves: axis.plot(curves.epoch, curves[key], label=key)
        axis.set_title(title); axis.set_xlabel('epoch'); axis.legend(); axis.grid(alpha=.2)
    plt.tight_layout(); plt.show()
else:
    print('Chưa có epoch main được ghi; xem status/log ở trên.')
""")
markdown("""**5. Kết quả sau train.** `thresholds_val.csv` chỉ dùng val. IDF1/IDSW dùng py-motmetrics trên player+goalkeeper tại IoU ≥ 0.5; đây là recipe local, không phải điểm leaderboard SoccerNet. CSV cũ là đối chiếu tổng pipeline, không phải ablation riêng tracker vì detector và train khác.

Video MP4 dùng mp4v tương thích OpenCV. Nếu frontend không phát được codec, mở file bằng player local; CSV/ảnh vẫn đọc bình thường.""")
code("""EVAL = RUN / 'evaluation'
for filename in ['detection_metrics.csv','tracking_comparison.csv','thresholds_val.csv']:
    p = EVAL / filename
    if p.exists():
        print(filename); display(pd.read_csv(p))
report = RUN / 'REPORT.md'
if report.exists(): display(Markdown(report.read_text(encoding='utf-8')))
for p in sorted(EVAL.glob('*_ellipse.mp4'))[:1]:
    print('Video:', p)
    display(Video(str(p), width=960, embed=False))
""")
markdown("""**6. Dừng an toàn nếu cần.** Ô này mặc định không dừng. Chỉ đổi `STOP_NOW=True` rồi chạy khi bạn muốn worker dừng ở cuối epoch và lưu checkpoint. Không dùng nó khi muốn chạy đủ 4 giờ.""")
code("""STOP_NOW = False
if STOP_NOW:
    print(request_stop(CONFIG_PATH))
else:
    print('STOP_NOW=False: không yêu cầu dừng')
""")
markdown("""**Bước tiếp theo sau lần thử:** xem ball recall và IDF1/IDSW; kiểm tra lại va chạm ở SNMOT-139, pan/blur ở 145, cờ góc và nhân viên áo phản quang. Chỉ thêm ReID/dữ liệu khó/model bóng mới khi số liệu chỉ ra vấn đề cần xử lý.

Nguồn: [Ultralytics training](https://docs.ultralytics.com/modes/train), [BoT-SORT](https://arxiv.org/abs/2206.14651), [PRTReID](https://arxiv.org/html/2401.09942v1), [video code](https://github.com/abdullahtarek/football_analysis).

Code video công khai đặt YOLOv5x 100 epoch; kết quả nhìn mượt còn do tracking/nội suy/cache màu. Không suy ra rằng train local tự cho accuracy tốt hơn Kaggle, hoặc hệ thống sẽ hoàn hảo chỉ sau 4 giờ.
""")
n=nb.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"CV Football GPT (CUDA local)","language":"python","name":"cvfootball-gpt"},"language_info":{"name":"python","version":"3.11"}})
nb.validate(n)
dst=project/'notebooks/01_local_train_4h.ipynb';dst.parent.mkdir(parents=True,exist_ok=True)
nb.write(n,dst)
print(dst)
