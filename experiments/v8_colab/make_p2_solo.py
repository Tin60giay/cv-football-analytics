import json,hashlib
from pathlib import Path
src=Path('experiments/v8_colab/solo.py').read_text(encoding='utf8')
def sub(a,b):
 global src
 assert a in src,a
 src=src.replace(a,b)
sub("else 3)","else 2)")
sub("(8 if","(5 if")
sub("names=['player','goalkeeper','referee','ball']","names=['ball']")
sub("work/'main'","work/'ball'")
sub("'yolo26m'","'yolo11s-p2-ball'")
sub("assert json.loads(z.read('manifest.json'))['names']==names","""assert json.loads(z.read('manifest.json'))['names']==['player','goalkeeper','referee','ball']
        z.extract('detector_best34.pt',work)
        assert sha(work/'detector_best34.pt')=='7e59027f3cc1e270292fb12bfb52a6879331dc35eb50dbf583f73a4e4280703e'""")
sub('            for k in imgs:',"""            if split=='train':
                extra=sorted(k for k in z.namelist() if k.startswith('ball/images/train/') and k.endswith('_crop.jpg'))
                assert len(extra)==1675
                imgs+=extra[:2] if qa else extra
            for k in imgs:""")
sub("""                z.extract(k,work)
                z.extract(k.replace('/images/','/labels/').replace('.jpg','.txt'),work)""","""                dst=work/k.replace('main/','ball/')
                dst.parent.mkdir(exist_ok=True,parents=True)
                dst.write_bytes(z.read(k))
                z.extract(k.replace('main/','ball/').replace('/images/','/labels/').replace('.jpg','.txt'),work)
            assert len(list(dst.parent.glob('*.jpg')))==len(imgs)""")
p2=Path('src/cvfootball/ball_specialist.py').read_text(encoding='utf8').split('def build_p2_config')[1].split('class FourRoleEnsemble')[0]
sub('def main():','def build_p2_config'+p2+'def main():')
sub("else:model=YOLO(cfg.get('initial','yolo26m.pt'))","""else:
            model=YOLO(str(build_p2_config(work))).load(str(work/'detector_best34.pt'))
            assert model.model.stride.tolist()==[4,8,16,32]""")
sub("map=float(t.fitness)","map=float(box.map)")
sub(" | player AP50 {hist[-1]['player']:.2%}","")
sub("publish(dest/'results.csv',out/'results.csv')","""publish(dest/'results.csv',out/'results.csv')
            if hist[-1]['map']>=max(r['map'] for r in hist):
                strip_optimizer(str(dest/'best.pt'),str(work/'export.pt'))
                publish(work/'export.pt',out/'best.pt')""")
sub("if player is not None and ball is not None and r['map']>=max(h['map'] for h in history) and r['player']>=player and r['ball']>=ball:\n        return 'target'","")
sub("if publish(Path(cfg['input']),archive)!=cfg['sha']:raise ValueError('Sai file ZIP.')","""shutil.copyfile(cfg['input'],archive)
        if sha(archive)!=cfg['sha']:raise ValueError('Sai file ZIP.')""")
sub("close_mosaic=2","close_mosaic=5")
compile(src,'train.py','exec')
cells=[]
def add(s,md=False):
 if not md:compile(s,'cell','exec')
 cells.append(dict(cell_type='markdown' if md else 'code',metadata={},source=s.splitlines(True),**({} if md else dict(execution_count=None,outputs=[]))))
add("""# 18 · YOLO11s-P2 chuyên bóng · SoccerNet
**Chạy tất cả** trên GPU. Huấn luyện riêng 1 lớp ball từ V7 best34, mở toàn bộ backbone. 10.050 ảnh toàn sân + 1.675 crop từ game 4/6/7/11. Chọn trọng số trên 1.000 ảnh toàn sân game 9. Không dùng game 8. Đây là phép đánh giá nội bộ.

Dừng sau 5 epoch liên tiếp không tăng AP50–95, tối đa 40 epoch. Mỗi epoch lưu results.csv, progress.json và hai slot luân phiên trên Drive. best.pt là trọng số suy luận. Khi Colab thu hồi GPU, chạy lại cùng tên để tiếp tục ở checkpoint gần nhất. Đổi tên nếu đổi kế hoạch. Không chạy hai phiên cùng tên. Phiên tự giải phóng sau khi lưu xong.""",True)
add("""from pathlib import Path
import os, sys, subprocess, json, re, time, signal
from google.colab import drive
RUN_NAME = 'p2_1280_patience5_40e'
MAX_EPOCHS = 40
PATIENCE = 5
RELEASE_GPU = True
assert re.fullmatch('[a-zA-Z0-9_-]{1,55}',RUN_NAME)
drive.mount('/content/drive')
my=Path('/content/drive/MyDrive')
home=my/'CVFootball_V8'
archive=next(p for p in (home/'soccer_v8.zip',my/'soccer_v8.zip') if p.exists() and p.stat().st_size==4007214183)
out=home/'specialist'/RUN_NAME
out.mkdir(parents=True,exist_ok=True)
app=Path('/content/cvfootball_p2')/RUN_NAME
app.mkdir(parents=True,exist_ok=True)
cfg=dict(input=str(archive),out=str(out),epochs=MAX_EPOCHS,patience=PATIENCE,sha='513fa1b0f4b94e93bfd9fa86482819cf3e9ca880319e50c3103f20acb73afa14',delta=0.,player=None,ball=None,minutes=0)
(app/'config.json').write_text(json.dumps(cfg))
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',WANDB_MODE='disabled',PYTHONUTF8='1',YOLO_OFFLINE='true')
subprocess.run(['nvidia-smi','--query-gpu=name,memory.free','--format=csv'],check=True)
subprocess.run([sys.executable,'-m','pip','install','-q','ultralytics==8.4.174'],check=True)
print('Drive',out,flush=True)""")
add("program=r'''"+src+"'''\n(app/'train.py').write_text(program,encoding='utf8')")
add("""for retry in [False,True]:
    job=subprocess.Popen([sys.executable,'-u','train.py']+(['1'] if retry else []),cwd=app,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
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
    print('Hết VRAM, thử lại batch 1.')
if job.returncode:raise RuntimeError('Kiểm tra log P2 ở trên.')
state=json.loads((out/'progress.json').read_text())
assert (out/'best.pt').stat().st_size>1000000
print('Best',max(state['history'],key=lambda r:r['map']),state['reason'],out/'best.pt',flush=True)
if RELEASE_GPU:
    from google.colab import runtime
    drive.flush_and_unmount()
    runtime.unassign()""")
dest=Path('colab_upload/V8/18_P2_Ball_Patience5.ipynb')
dest.write_text(json.dumps(dict(nbformat=4,nbformat_minor=0,metadata=dict(accelerator='GPU',colab=dict(gpuType='L4'),kernelspec=dict(name='python3',display_name='Python 3')),cells=cells),ensure_ascii=False,indent=1),encoding='utf8')
print(dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())
