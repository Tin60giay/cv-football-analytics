from pathlib import Path
import json,hashlib,shutil,re,sys
src=Path(__file__).resolve().parent
base=src.parents[1]
g=base/'references/upstream/GTATrack-STC2025'
bundle={}
def put(f,name=None):
    bundle[name or f.name]=f.read_text(encoding='utf-8-sig')
for f in ['__init__.py','data.py','pipeline.py','ball_specialist.py','offline_refinement.py','vendor/__init__.py','vendor/osnet.py','vendor/GTA_LINK_LICENSE.txt','vendor/OSNET_LICENSE.txt']:
    put(base/'src/cvfootball'/f,'cvfootball/'+f)
put(base/'configs/botsort_local.yaml')
put(src.parent/'v8_screen/screen.py')
for f in ['train.py','test_v8.py','evaluate.py','run_all.py']:
    if (src/f).exists():put(src/f)
for f in (g/'Deep-EIoU/Deep-EIoU/tracker').glob('*.py'):
    put(f,'tracker/'+f.name)
bundle['tracker/__init__.py']=''
s=bundle['tracker/matching.py']
s=re.sub(r'np\.float\b','float',s)
bundle['tracker/matching.py']=s.replace('from cython_bbox import bbox_overlaps as bbox_ious','''# NumPy equivalent of inclusive-pixel cython_bbox overlap
def bbox_ious(a,b):
    lo=np.maximum(a[:,None,:2],b[None,:,:2])
    hi=np.minimum(a[:,None,2:],b[None,:,2:])
    inter=np.maximum(0,hi-lo+1).prod(2)
    area=lambda x:(x[:,2:]-x[:,:2]+1).prod(1)
    return inter/np.maximum(1e-9,area(a)[:,None]+area(b)[None,:]-inter)''')
for f in ['Tracklet.py','refine_tracklets.py']:put(g/'gta-link'/f)
bundle['refine_tracklets.py']=bundle['refine_tracklets.py'].replace('from loguru import logger','import logging as logger').replace('import seaborn as sns','').replace('    sns.heatmap','    import seaborn as sns\n    sns.heatmap')
# Avoid accidental use of project import paths on Colab.
bundle['screen.py']=bundle['screen.py'].replace("sys.path.insert(0,str(ROOT/'src' if (ROOT/'src').exists() else ROOT.parents[1]/'src'))","")
archive=base/'colab_upload/V8/soccer_v8.zip'
digest=src/'digest.txt'
if not digest.exists() or digest.stat().st_mtime<archive.stat().st_mtime:
    with archive.open('rb') as f:digest.write_text(hashlib.file_digest(f,'sha256').hexdigest())
sha=digest.read_text()
for f,s in bundle.items():
    if f.endswith('.py'):compile(s,f,'exec')
if 'qa' in sys.argv:
    dest=src/'qa'
    for f,s in bundle.items():
        path=dest/f;path.parent.mkdir(exist_ok=True,parents=True);path.write_text(s,encoding='utf8')
    cfg=dict(input=str(archive),output=str(dest/'drive'),sha=sha,revision='v8.1',quick=True,epochs={'M':2,'P2':2,'L':2},
             init={'M':str(base/'experiments/yolo26_round1/qa_run/assets/yolo26m.pt'),'L':str(base/'experiments/yolo26_round1/qa_run/assets/weights/yolo26n.pt')})
    (dest/'config.json').write_text(json.dumps(cfg))
    sys.exit()
import zlib,base64
cells=[]
def add(code,md=False):
    cell={'cell_type':'markdown' if md else 'code','id':'cv8-'+str(len(cells)),'metadata':{},'source':code.splitlines(True)}
    if not md:
        cell.update(execution_count=None,outputs=[])
        compile(code,'cell'+str(len(cells)),'exec')
    cells.append(cell)
add("""# CV Football V8 · So sánh trên SoccerNet
**Một lần Run all** cho A100 hoặc L4. Các model chạy tuần tự trên một GPU. Khi Colab ngắt, mở lại notebook và Run all với cùng tên. Có thể cần nhiều phiên.

1. Chép **soccer_v8.zip** nguyên file vào thư mục gốc **My Drive** hoặc **My Drive/CVFootball_V8**. Chỉ cần tải một lần.
2. Chọn GPU trong Runtime → Change runtime type. Giữ Internet để tải thư viện và trọng số chính thức. Bấm Run all và cho phép kết nối Drive.
3. Mở **My Drive/CVFootball_V8/runs** để theo dõi. Nên dành khoảng 8 GiB trống trên Drive trước khi tải ZIP và 12 GiB ổ cục bộ Colab. Không mở hai phiên cùng ghi một tên.

Gói chứa 10.050 ảnh train lấy cách 5 frame từ game 4/6/7/11 và 1.675 crop bổ sung cho bóng. Game 9 có 1.000 ảnh validation. Game 8 có 570 ảnh kiểm tra lại. 7 clip dài 30 giây dùng cho tracking. Đây là cách chia nội bộ theo trận. Game 7 và 11 thuộc test gốc SoccerNet, game 8 đã xem trước. Không dùng làm kết quả leaderboard.""",True)
add("""#@title 1 · Cấu hình
RUN_NAME = 'v8_01' #@param {type:"string"}
QUICK = False #@param {type:"boolean"}
EPOCH_M = 20 #@param {type:"integer"}
EPOCH_L = 20 #@param {type:"integer"}
EPOCH_P2 = 20 #@param {type:"integer"}
from pathlib import Path
import sys,os,re,json,shutil,subprocess
assert re.fullmatch(r'[a-zA-Z0-9_-]{1,48}',RUN_NAME)
assert min(EPOCH_M,EPOCH_L,EPOCH_P2)>0
from google.colab import drive
drive.mount('/content/drive')
my=Path('/content/drive/MyDrive')
home=my/'CVFootball_V8'
source=next((p for p in [home/'soccer_v8.zip',my/'soccer_v8.zip'] if p.is_file()),None)
if source is None:raise FileNotFoundError('Đặt soccer_v8.zip tại My Drive rồi chạy lại.')
if source.stat().st_size!=4007214183:raise IOError('File chưa tải đủ hoặc không đúng phiên bản.')
name=RUN_NAME+('_quick' if QUICK else '_full')
out=home/'runs'/name
app=Path('/content/cvfootball_v8')/name
app.mkdir(exist_ok=True,parents=True)
cfg=dict(output=str(out),input=str(source),quick=QUICK,revision='v8.1',
         sha='DIGEST',epochs={'M':EPOCH_M,'L':EPOCH_L,'P2':EPOCH_P2} if not QUICK else dict(M=2,L=2,P2=2))
print(source,out,sep=chr(10))
subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.free','--format=csv'],check=True)""".replace('DIGEST',sha))
add("""**FULL mặc định** dùng ảnh 1280, AdamW, AMP và patience 8. A100 dùng batch M/L/P2 lần lượt 8/6/6, L4 dùng 3/2/2. Nếu hết VRAM khi train, thử lại batch 1. Khi chuyển GPU giữ nguyên độ phân giải và lịch epoch. Batch khác có thể làm kết quả số học thay đổi.

**QUICK** chạy 2 epoch trên 12 ảnh ở 320, đánh giá rút gọn và xử lý 24 frame đầu của 2 clip. Dùng để kiểm tra kỹ thuật. Kết quả lưu riêng. Nếu sửa số epoch của FULL, đổi RUN_NAME.""",True)
add("""#@title 2 · Cài môi trường
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
                  YOLO_CONFIG_DIR=str(app/'yolo_cfg'),WANDB_MODE='disabled',PYTHONUTF8='1')
subprocess.run([sys.executable,'-m','pip','install','-q','ultralytics==8.4.174','motmetrics==1.4.0','lap>=0.5.12','pandas>=2.2,<3','scikit-learn','ftfy','regex'],check=True)
subprocess.run([sys.executable,'-c',"import torch,ultralytics,cv2,lap,motmetrics;assert torch.cuda.is_available(), 'Chọn GPU';print(ultralytics.__version__,torch.__version__,torch.cuda.get_device_name(0))"],check=True)
print('H.264' if shutil.which('ffmpeg') else 'MP4V')""")
packed=base64.b64encode(zlib.compress(json.dumps(bundle).encode(),9)).decode()
add("""#@title 3 · Khôi phục mã nguồn V8, không tải code từ Drive
import zlib,base64
payload=(\n"""+''.join(repr(packed[i:i+110])+'\n' for i in range(0,len(packed),110))+""")
modules=json.loads(zlib.decompress(base64.b64decode(payload)))
for filename,txt in modules.items():
    f=app/filename
    f.parent.mkdir(parents=True,exist_ok=True)
    f.write_text(txt,encoding='utf8')
(app/'config.json').write_text(json.dumps(cfg))
print(sorted(modules))""")
cells[-1]['metadata']['cellView']='form'
add("""## Quy trình tự động

- Đọc ZIP từ Drive một lần vào ổ Colab, kiểm tra SHA256, giải nén và dựng nhãn. Thứ tự bốn lớp là player, goalkeeper, referee, ball. P2 chỉ có lớp ball.
- Đánh giá V7 best34, huấn luyện YOLO26m, YOLO11s-P2 từ best34 và YOLO26l. M và L khởi tạo từ trọng số COCO. YOLOE-26x chạy zero-shot bằng bốn prompt tiếng Anh. Tất cả dùng box để chấm.
- Lưu dự đoán theo model và clip. BoT-SORT và Deep-EIoU dùng cùng box người. Thử Sports OSNet, nối đoạn V7, GTA-Link, bỏ phiếu màu đội và nối khoảng trống ngắn. Bóng có sáu cấu hình gồm lọc V7, quan sát, top 1 và ba cách chọn quỹ đạo offline.
- Sau mỗi epoch lưu cả last.pt, best.pt, results.csv và checksum vào hai thư mục slot0/slot1 luân phiên. Lần sau tự tìm epoch hợp lệ mới nhất, khôi phục optimizer và EMA. Nếu ngắt giữa epoch thì làm lại epoch đó. best.pt bên ngoài slot chỉ dùng để suy luận.
- Nếu một nhánh lỗi, các nhánh độc lập vẫn chạy. Mở **logs/** và **status.json** để xem lỗi. Chạy lại cùng tên sau khi xử lý. Chỉ dùng checkpoint tin cậy do chính bạn tạo.""",True)
add("""#@title 4 · Train, đánh giá và xuất video
job=subprocess.Popen([sys.executable,'-u','run_all.py'],cwd=app,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
try:
    for msg in job.stdout: print(msg,end='',flush=True)
    job.wait()
except KeyboardInterrupt:
    import signal
    os.killpg(job.pid,signal.SIGTERM)
    raise
print('Kết quả',out)
if job.returncode:print('Có bước chưa hoàn thành. Xem trạng thái bên dưới.')""")
add("""## Đọc kết quả

Chỉ game 9 được dùng để chọn cấu hình. Điểm người ưu tiên IDF1, sau đó độ đúng đội và ít lần đổi ID. Điểm bóng ưu tiên F1 rồi precision. Điểm AP tính trên box với bộ ghép chung theo confidence. P2 chỉ chấm lớp bóng. IDF1 áp dụng cho cầu thủ và thủ môn. F1 bóng tính theo IoU ≥ 0,5 và giữ cả hai nhãn ở frame có hai bóng. Chỉ vẽ tối đa một bóng mỗi frame. Dấu vàng là quan sát, xám là dự đoán hoặc nội suy.

Các tốc độ đọc ảnh và suy luận chưa bao gồm tracking và xuất video. Tỷ lệ lấy trung bình theo clip, số lỗi lấy tổng. **tables.zip** gom các bảng và lịch sử train. Video đối chứng và video được chọn nằm trong **videos/**. Mỗi model có **best.pt** riêng, tên cấu hình cuối nằm trong **choice.json**.""",True)
add("""#@title 5 · Xem kết quả và biểu đồ
import pandas as pd
from IPython.display import display
import matplotlib.pyplot as plt
for key in ['status','choice']:
    f=out/(key+'.json')
    if f.exists():print(key,json.loads(f.read_text()))
for key in ['detectors','ball_summary','people_summary']:
    f=out/(key+'.csv')
    if not f.exists():continue
    table=pd.read_csv(f)
    if key=='detectors':table=table[table['sample'].isin(['val','test'])].drop(columns=['sha'])
    print(key)
    display(table.round(4))
fig,axes=plt.subplots(1,2,figsize=(12,4))
for tag in ['M','L','P2']:
    f=out/tag/'results.csv'
    if f.exists():
        data=pd.read_csv(f)
        axes[int(tag=='P2')].plot(data.epoch,data['metrics/mAP50-95(B)'],label=tag)
for ax,title in zip(axes,['4 lớp • validation','Bóng P2 • validation']):
    ax.set(title=title,xlabel='Epoch',ylabel='mAP50–95')
    if ax.lines:ax.legend()
    ax.grid(alpha=.2)
fig.tight_layout()
fig.savefig(out/'curves.png',dpi=140)
plt.show()
print([p.name for p in (out/'videos').glob('*.mp4')])
if job.returncode:raise RuntimeError('Kết quả một phần. Kiểm tra logs và status.json trước khi dùng số liệu.')""")
add("""### Nguồn và phạm vi
[GTATrack STC 2025](https://github.com/ron941/GTATrack-STC2025/tree/fa554145687e9b126c492072d205e42bfe01bc5b) cung cấp mã Deep-EIoU và GTA-Link. Bản tích hợp dùng IoU NumPy thay cython_bbox, OSNet SportsMOT và adapter ghép hàng. [Ultralytics](https://docs.ultralytics.com/models/yoloe/) cung cấp YOLOE. Các biến thể quỹ đạo và vote do dự án triển khai. Không huấn luyện TOTNet hay chấm mask segmentation. Chỉ dùng nội bộ với dữ liệu và trọng số được phép sử dụng.""",True)
nb=dict(cells=cells,nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3'),accelerator='GPU',colab={'name':'16_V8_Colab_A100_L4.ipynb'}))
file=base/'notebooks/16_V8_Colab_A100_L4.ipynb'
file.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
assert json.loads(zlib.decompress(base64.b64decode(packed)))==bundle
print(file,file.stat().st_size)
