from pathlib import Path
import shutil,nbformat as nb
r=Path(__file__).resolve().parent
base=r.parents[1]
n=nb.v4.new_notebook(metadata=dict(accelerator='GPU',kernelspec=dict(name='python3',language='python',display_name='Python 3')))
def add(s,md=False):
    if not md:compile(s,'cell','exec')
    n.cells.append((nb.v4.new_markdown_cell if md else nb.v4.new_code_cell)(s))
add("""# CV Football V8 · Một lượt YOLO26m
**Chỉ train YOLO26m** với trọng số COCO, 10.050 ảnh train và 1.000 ảnh validation, 4 lớp. Không chạy model tiếp theo, tracking, video hay tập game 8. Dùng lại soccer_v8.zip của notebook 16. Chọn GPU A100 hoặc L4 và Run all.

**Mặc định** · Tối đa 20 epoch, không giới hạn thời gian và không dừng theo ngưỡng AP. Dùng Run all với cùng tên để tiếp tục nếu Colab ngắt.

**Early stopping** · Sau mỗi epoch, so sánh mAP50–95 trung bình bốn lớp trên game 9 với mức cao nhất đã đạt. Dừng sau 3 epoch liên tiếp không tăng. Mỗi lần tăng dù nhỏ đều đặt lại bộ đếm. AP50 của cầu thủ và bóng được ghi riêng để theo dõi. Để tránh dừng do nhiễu khi điểm còn tăng chậm, giữ MIN_GAIN_PP = 0.

**Lưu và dừng thủ công** · Chờ dòng [Drive OK] rồi bấm dừng ô train. Hai slot checkpoint có optimizer, EMA và lịch sử. Có thể dùng best.pt trong slot của epoch vừa lưu. Nếu dừng giữa epoch, lần kế tiếp bắt đầu từ epoch hoàn tất gần nhất. Mỗi lượt dùng thư mục riêng với notebook FULL.""",True)
add("""#@title 1 · Kế hoạch và Drive
RUN_NAME = 'v8_m_20e_01' #@param {type:"string"}
MAX_EPOCHS = 20 #@param {type:"integer"}
PATIENCE = 3 #@param {type:"integer"}
MIN_GAIN_PP = 0.0 #@param {type:"number"}
STOP_AT_TARGET = False #@param {type:"boolean"}
PLAYER_AP50 = 90 #@param {type:"number"}
BALL_AP50 = 40 #@param {type:"number"}
SESSION_MINUTES = 0 #@param {type:"integer"}
RELEASE_GPU_AFTER_SUCCESS = False #@param {type:"boolean"}
from google.colab import drive
from pathlib import Path
import sys,os,subprocess,json,re,signal
assert re.fullmatch('[a-zA-Z0-9_-]{1,48}',RUN_NAME)
assert 1<=PATIENCE and MAX_EPOCHS>=1 and SESSION_MINUTES>=0
assert 0<=MIN_GAIN_PP<=100 and 0<=PLAYER_AP50<=100 and 0<=BALL_AP50<=100
drive.mount('/content/drive')
my=Path('/content/drive/MyDrive')
home=my/'CVFootball_V8'
source=next((p for p in [my/'soccer_v8.zip',home/'soccer_v8.zip'] if p.is_file() and p.stat().st_size==4007214183),None)
if not source:raise FileNotFoundError('Đưa soccer_v8.zip nguyên file vào My Drive hoặc My Drive/CVFootball_V8.')
out=home/'solo'/RUN_NAME
app=Path('/content/cvfootball_solo')/RUN_NAME
app.mkdir(parents=True,exist_ok=True)
cfg=dict(input=str(source),out=str(out),sha='DIGEST',epochs=MAX_EPOCHS,patience=PATIENCE,delta=MIN_GAIN_PP/100,
         player=PLAYER_AP50/100 if STOP_AT_TARGET else None,ball=BALL_AP50/100 if STOP_AT_TARGET else None,minutes=SESSION_MINUTES)
(app/'config.json').write_text(json.dumps(cfg))
print('Thư mục riêng',out)
subprocess.run(['nvidia-smi','--query-gpu=name,memory.free','--format=csv'],check=True)""".replace('DIGEST',(r/'digest.txt').read_text()))
add("""A100 batch 8, L4 batch 3, cùng độ phân giải 1280. Nếu CUDA hết bộ nhớ, tiến trình thử lại batch 1. SESSION_MINUTES > 0 sẽ tạm dừng sau epoch vượt ngân sách phút. Bật STOP_AT_TARGET nếu muốn dừng khi một epoch tốt nhất đồng thời đạt cả hai ngưỡng AP50. Có thể đổi GPU hoặc thời lượng giữa các phiên. Đổi RUN_NAME nếu thay lịch epoch, ngưỡng dừng hoặc muốn thử từ đầu.

**RELEASE_GPU_AFTER_SUCCESS** mặc định tắt để bạn có thời gian xem kết quả. Nếu chỉ dùng runtime này cho notebook, bật để yêu cầu Colab giải phóng runtime sau khi đã lưu kết quả, kể cả khi chạm mốc thời gian. Dữ liệu chỉ nằm trong /content sẽ mất. Nếu tắt, hãy ngắt và xóa runtime sau khi dùng xong.""",True)
add("""#@title 2 · Cài Ultralytics
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',WANDB_MODE='disabled',PYTHONUTF8='1')
subprocess.run([sys.executable,'-m','pip','install','-q','ultralytics==8.4.174'],check=True)
subprocess.run([sys.executable,'-c',"import torch,ultralytics;assert torch.cuda.is_available();print(torch.cuda.get_device_name(0),ultralytics.__version__)"],check=True)""")
add("#@title 3 · Mã train và checkpoint\nprogram=r'''"+(r/'solo.py').read_text(encoding='utf-8-sig')+"'''\n(app/'solo.py').write_text(program,encoding='utf8')")
n.cells[-1].metadata['cellView']='form'
add("""#@title 4 · Train duy nhất YOLO26m
import time
for retry in [False,True]:
    cmd=[sys.executable,'-u','solo.py']+(['1'] if retry else [])
    job=subprocess.Popen(cmd,cwd=app,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
    tick=0
    try:
        for line in job.stdout:
            if '%' in line and '/' in line and '[Drive OK]' not in line:
                if time.monotonic()-tick<45:continue
                tick=time.monotonic()
            print(line,end='',flush=True)
        job.wait()
    except KeyboardInterrupt:
        if job.poll() is None:os.killpg(job.pid,signal.SIGTERM)
        raise
    if job.returncode!=42 or retry:break
    print('Hết VRAM, thử batch 1.')
if job.returncode:raise RuntimeError('Train chưa xong. Kiểm tra lỗi phía trên trước khi chạy tiếp.')""")
add("""#@title 5 · Xem điểm, lý do dừng và model đã lưu
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
s=json.loads((out/'progress.json').read_text())
d=pd.DataFrame(s['history']).set_index('epoch')*100
d.columns=['mAP50–95' if k=='map' else 'AP50 '+k for k in d.columns]
display(d.round(2))
print({'budget':'Tạm nghỉ theo thời gian. Run all để tiếp tục.', 'target':'Đạt mục tiêu.', 'plateau':'Mức tăng quá nhỏ.', 'native':'Early stopping Ultralytics.', 'limit':'Đạt trần epoch.'}.get(s['reason'],s['reason']))
print('Trọng số tốt nhất',out/'best.pt')
ax=d.plot(marker='o',figsize=(10,4),ylabel='%',grid=True,ylim=(0,100),xticks=d.index)
ax.figure.tight_layout()
ax.figure.savefig(out/'metrics.png',dpi=130)
plt.show()
if RELEASE_GPU_AFTER_SUCCESS and job.returncode==0:
    from google.colab import runtime
    drive.flush_and_unmount()
    runtime.unassign()""")
add("""**Dữ liệu nội bộ** · Game 4/6/7/11 dùng để train, game 9 dùng để chọn best.pt. Game 7 và 11 thuộc test gốc. Không dùng điểm này làm kết quả chính thức SoccerNet. best.pt ở thư mục chính dùng cho suy luận. File slot0/last.pt và slot1/last.pt dành cho tiếp tục huấn luyện. Chỉ sử dụng checkpoint tin cậy do bạn tạo.""",True)
nb.validate(n)
target=base/'notebooks/17_V8_YOLO26m_EarlyStop.ipynb'
nb.write(n,target)
shutil.copyfile(target,base/'colab_upload/V8'/target.name)
nb.validate(nb.read(target,as_version=4))
print(target.stat().st_size)
