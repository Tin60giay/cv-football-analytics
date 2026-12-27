"""Generate an inspectable, self-contained Kaggle notebook; preserve V6 evidence."""
from pathlib import Path
import ast
import copy
import hashlib
import json
import textwrap
import zipfile
PROJECT=Path(__file__).resolve().parents[1];DEST=PROJECT/'kaggle/v7';DEST.mkdir(exist_ok=True)
modules={}
for name in ['data','pipeline','experiment','monitoring','distributed']:
    modules[f'cvfootball/{name}.py']=(PROJECT/f'kaggle/src/cvfootball/{name}.py').read_text(encoding='utf-8')
modules['cvfootball/pipeline.py']=modules['cvfootball/pipeline.py'].replace('cls=NAMES[int(b[5])], conf=float(b[4]),','cls=model.names[int(b[5])], conf=float(b[4]),')
modules['cvfootball/data.py']=modules['cvfootball/data.py'].replace('version=1, names=NAMES','version=7, names=NAMES').replace('x2 - x1 <= 1 or y2 - y1 <= 1','x2 - x1 <= 0 or y2 - y1 <= 0')
for name in ['offline_refinement','foundation_audit','ball_specialist','detection_diagnostics']:
    modules[f'cvfootball/{name}.py']=(PROJECT/f'src/cvfootball/{name}.py').read_text(encoding='utf-8')
for name in ['osnet.py','__init__.py','OSNET_LICENSE.txt','GTA_LINK_LICENSE.txt']:
    modules['cvfootball/vendor/'+name]=(PROJECT/'src/cvfootball/vendor'/name).read_text(encoding='utf-8')
modules['cvfootball/__init__.py']=''
modules['legacy_runner.py']=(PROJECT/'kaggle/runner.py').read_text(encoding='utf-8')
modules['runner.py']=(PROJECT/'kaggle/v7_runner.py').read_text(encoding='utf-8')
modules['notebook_ui.py']=(PROJECT/'kaggle/notebook_ui.py').read_text(encoding='utf-8')

def replace_once(source,old,new):
    if source.count(old)!=1:raise RuntimeError(f'Anchor count {source.count(old)}: {old[:100]}')
    return source.replace(old,new,1)

source=modules['cvfootball/experiment.py']
source=replace_once(source,'model = YOLO(str(model_path))',"""model = YOLO(str(model_path))
        if not resume and config.get('model_arch'):
            model = YOLO(config['model_arch']).load(str(model_path))""")
source=replace_once(source,'class_names=NAMES,','class_names=self.config.get("metric_names",NAMES),')
source=replace_once(source,'        atomic_json(self.run / "metadata.json", meta)',
    '''        previous_metadata=self.run / "metadata.json"
        if previous_metadata.exists():
            previous=json.loads(previous_metadata.read_text(encoding='utf-8'))
            if previous.get('init_model_sha256')!=meta['init_model_sha256']:
                raise RuntimeError('Model nguồn đổi trong cùng RUN_ID; đổi RUN_ID trước khi train để không resume nhầm checkpoint.')
        atomic_json(self.run / "metadata.json", meta)''')
source=replace_once(source,'hsv_h=.015, hsv_s=.5, hsv_v=.3, fliplr=.5, close_mosaic=0,',
    'hsv_h=.005, hsv_s=.25, hsv_v=.2, scale=.1, translate=.05, warmup_epochs=3., cos_lr=True, lrf=.1, fliplr=.5, close_mosaic=0,')
modules['cvfootball/experiment.py']=source
source=modules['cvfootball/monitoring.py']
source=replace_once(source,'for role in NAMES:\n            sub=per_class[per_class.cls==role]',
    'for role in per_class.cls.unique():\n            sub=per_class[per_class.cls==role]')
source=replace_once(source,'color=COLORS[NAMES[int(cls)]]','color=COLORS[model.names[int(cls)]]')
source=replace_once(source,'cls=NAMES[int(cls)],AP50=', 'cls=trainer.data["names"][int(cls)],AP50=')
modules['cvfootball/monitoring.py']=source
for name,source in modules.items():
    path=DEST/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(source,encoding='utf-8')
    if name.endswith('.py'):ast.parse(source,filename=name)

cells=[]
def md(id,text):cells.append(dict(cell_type='markdown',id=id,metadata={},source=textwrap.dedent(text).strip().splitlines(keepends=True)))
def code(id,text):
    text=textwrap.dedent(text).strip()+'\n'
    ast.parse(text.partition('\n')[2] if text.startswith('%%writefile ') else text,filename=id)
    cells.append(dict(cell_type='code',id=id,metadata={},source=text.splitlines(keepends=True),execution_count=None,outputs=[]))

md('overview','''
# CV Football V7 — kiểm tra toàn bộ nền tảng, thử học bóng nhỏ trong 4 giờ

**Hệ thống vẫn có 4 vai trò:** player / goalkeeper / referee / ball. Bản này giữ detector
best34 cho người, thủ môn và trọng tài; thử một model phụ chỉ học bóng từ backbone best34.
Nhánh bóng có head P2 stride 4 và crop ngữ cảnh TRAIN; head mới cần học, chưa có bằng chứng AP tốt hơn.
Nếu VAL không vượt model cũ, pipeline tiếp tục dùng bóng của model cũ.

V6 đã dừng bởi patience sau 22 epoch, không phải hết GPU; fine-tune gần như không tăng AP
và làm AP thủ môn giảm. Vì vậy không lặp nguyên công thức đó hoặc ép chạy đủ 4 giờ.
**4 giờ là trần main train**, patience 20 có thể kết thúc sớm. Cài đặt, smoke, VAL và render nằm ngoài trần.

Thứ tự: config → runtime đã sửa dependency → Input/model hash → mã hỗ trợ → audit & ảnh GT thật
→ baseline VAL → train thẳng hai GPU → chọn bóng trên VAL → chẩn đoán FP/FN 4 vai trò
→ chọn hậu xử lý ID/phân đội trên 4 clip VAL → 3 video regression. Mỗi bước có mục đích riêng.

Tracking mới dùng OSNet pretrained SportsMOT + nối tracklet theo ý tưởng GTA; phân đội gom
phiếu áo sạch của cả tracklet. Đây là **offline**, dùng thông tin về sau trong clip, chưa phải realtime.
Không dùng nhãn GT để sửa ID hoặc gán đội khi suy luận. Các clip regression đã được xem trước,
không gọi là final test. Chưa có hiệu chỉnh sân: chưa báo km/h, việt vị hoặc nguy cơ phạm lỗi.

**Input cần gắn:** dataset SoccerNet hiện có và `cvfootball_v7_assets.zip` đã cung cấp.
Chọn GPU T4 ×2 và Internet ON. Run All chỉ chạy một phiên. Không chạy song song với notebook cũ.
Notebook 09 chạy thẳng main train, `RUN_SMOKE=False`; notebook 10 chỉ dành cho lúc chủ động muốn kiểm tra smoke.
''')
md('config-purpose','''
## 1. Cấu hình

Đầu ra là cấu hình, chưa train. Batch 8 là tổng cả hai GPU, 4 ảnh/GPU: P2 tốn bộ nhớ hơn P3.
`RUN_SMOKE=False` bỏ epoch smoke trước main train. `BALL_P2=False` là nhánh đối chứng dùng kiến trúc cũ;
đổi `RUN_ID` khi đổi cấu hình, không gộp các thí nghiệm. Crop chỉ áp dụng TRAIN, VAL giữ ảnh gốc.
`OFFLINE_REFINEMENT` bật bước thử và chỉ được áp dụng khi qua kiểm tra VAL.
''')
code('config','''
from pathlib import Path
import json,os,sys,subprocess,time,re
TRAIN_ROOT='/kaggle/input/cvfb-soccernet-tracking/train/train'
TEST_ROOT='/kaggle/input/cvfb-soccernet-tracking/test/test'
RUN_ID='v7_ball_p2_4h'
SMOKE_ONLY=False
RUN_SMOKE=False  # Main train chạy thẳng; chỉ notebook10 mới smoke.
BALL_P2=True
OFFLINE_REFINEMENT=True
TRAIN_HOURS=4.0
PATIENCE=20
BATCH=8
IMGSZ=1280
TRAIN_DEVICES=[0,1]
AUTO_BROWSER_DOWNLOAD=True
ROOT=Path('/kaggle/working/cvfootball_v7');ROOT.mkdir(exist_ok=True)
RUNTIME=Path('/kaggle/working/cvfootball_runtime_v7');RUNTIME.mkdir(exist_ok=True)
run=ROOT/'project_GPT/runs'/RUN_ID;run.mkdir(parents=True,exist_ok=True)
for folder in [TRAIN_ROOT,TEST_ROOT]:
    if not Path(folder).is_dir():raise FileNotFoundError('Đợi Input tải xong hoặc sửa đường dẫn: '+folder)
for folder in ['cvfootball','cvfootball/vendor']:(RUNTIME/folder).mkdir(exist_ok=True)
print('Kernel:',sys.version,'| run:',run)
''')
md('runtime-purpose','''
## 2. Runtime

Kế thừa Torch/CUDA của Kaggle, kiểm tra giải phụ thuộc trước cài, venv không gọi ensurepip.
Không cài cả hai loại OpenCV. Đây là bộ runtime đã sửa sau lỗi Python 3.13/OpenCV của V6;
không cài requirements cũ của các repo nghiên cứu vào Kaggle.
''')
code('install',(PROJECT/'kaggle/install_runtime_cell.py').read_text(encoding='utf-8'))
md('assets-purpose','''
## 3. Xác thực model Input

Đọc model từ `SOURCE_MODEL_ROOT`: ưu tiên best.pt hoặc file .pt duy nhất trong thư mục đã chỉ định;
không buộc bạn đổi tên file thành detector_best34.pt. Kiểm tra schema4 vai trò và ghi SHA256 nguồn.
Nếu hash khác best34 đã kiểm tra, ghi rõ đây là checkpoint bạn gắn, không gọi nó là epoch34.
ZIP assets vẫn được hỗ trợ. OSNet thiếu trong Input sẽ tải từ nguồn public chính thức của Deep-EIoU,
xác thực hash checkpoint trước khi đọc state_dict; cần Internet ON. Nó dùng cho hậu xử lý, không train trong4h.
''')
hashes={name:hashlib.sha256((PROJECT/'assets/models'/name).read_bytes()).hexdigest()
        for name in ['detector_best34.pt','osnet_sportsmot_state.pt']}
asset_cell=(PROJECT/'kaggle/resolve_v7_assets.py').read_text(encoding='utf-8')+f'''
# Đường dẫn MODEL Input bạn đã gắn; có thể đặt đường dẫn .pt cụ thể thay thư mục.
SOURCE_MODEL_ROOT='/kaggle/input/models/tun1kit/fuutbul-detection-v1/pytorch/default/1'
EXPECTED={hashes!r}
models=resolve_v7_assets(ROOT,RUNTIME,PYTHON,EXPECTED,SOURCE_MODEL_ROOT)
'''
code('assets',asset_cell)
(DEST/'replacement_assets_cell.py').write_text(asset_cell,encoding='utf-8')

descriptions={
 'cvfootball/data.py':'Đọc dữ liệu/metadata, giữ split theo game, chuyển nhãn 4 vai trò. Chưa train.',
 'cvfootball/pipeline.py':'BoT-SORT gốc, bù camera sparse optical flow, bóng với gap ngắn có trạng thái observed/predicted; ID chữ trên đầu không có khung nhãn.',
 'cvfootball/experiment.py':'Huấn luyện có checkpoint, giới hạn giờ và early stop; được gọi giống nhau ở cả hai GPU.',
 'cvfootball/distributed.py':'Torchrun hai GPU, đồng bộ thời hạn/lịch học; rank 0 lưu checkpoint và event.',
 'cvfootball/monitoring.py':'Event tiến độ, loss/AP thật, chẩn đoán hội tụ heuristic và snapshot best mỗi 10 epoch.',
 'cvfootball/ball_specialist.py':'Crop bóng chỉ từ TRAIN, P2 stride 4, ghép kết quả về schema 4 vai trò. Class 0 của model phụ là ball.',
 'cvfootball/foundation_audit.py':'Thống kê kích thước vật thể sau resize, nhãn lỗi, ảnh trùng mẫu giữa split và độ mờ ảnh thật.',
 'cvfootball/detection_diagnostics.py':'Phân biệt FP nền với nhầm vai trò, xuất crop lỗi theo lớp để xem cờ vàng; không tự coi mọi FP là nhãn âm đúng.',
 'cvfootball/offline_refinement.py':'OSNet thể thao + nối tracklet có ràng buộc thời gian/vị trí/scene/vai trò; phiếu áo sạch theo tracklet.',
 'cvfootball/vendor/osnet.py':'Mã kiến trúc OSNet của Torchreid (MIT), giữ giấy phép bên dưới.',
 'runner.py':'Điều phối độc lập: audit → smoke → baseline → train → chọn VAL → test/render; có thể chạy evaluation riêng sau lỗi hậu xử lý.',
 'notebook_ui.py':'Hiển thị event thật và thử tải snapshot về browser. Kaggle có thể chặn tải tự động; Output vẫn lưu.',
 'legacy_runner.py':'Chỉ tái sử dụng hàm preflight CUDA/Input đã kiểm tra. Runner chính nằm trong runner.py.',
}
for name,source in modules.items():
    if not source.strip():continue
    md('purpose-'+name.replace('/','-').replace('.','-'),f'### Mã hỗ trợ: `{name}`\n\n'+descriptions.get(name,'Giấy phép và thông tin nguồn của thành phần đi kèm.'))
    if name.endswith('.txt'):
        # writefile is not Python here; keep the license as notebook prose plus an explicit write.
        md('license-'+name.replace('/','-').replace('.','-'),'```text\n'+source+'\n```')
        code('write-license-'+name.replace('/','-').replace('.','-'),f'(RUNTIME/{name!r}).write_text({source!r},encoding="utf-8")')
    else:code('module-'+name.replace('/','-').replace('.','-'),'%%writefile '+str(Path('/kaggle/working/cvfootball_runtime_v7')/name).replace('\\','/')+'\n'+source)

md('save-purpose','''
## 4. Lưu cấu hình và tạo hàm chạy worker

Worker chạy độc lập với Codex. Dừng cell bằng Interrupt sẽ ngắt cả nhóm tiến trình;
checkpoint epoch hoàn tất vẫn ở Output. `run_worker('evaluate')` chỉ test lại, không train.
''')
code('save-config','''
config=dict(workspace=str(ROOT),run_id=RUN_ID,model_init=str(models/'detector_best34.pt'),
    model_arch=str(run/'yolo11s-ball-p2.yaml') if BALL_P2 else None,metric_names=['ball'],ball_p2=BALL_P2,
    sports_reid_weights=str(models/'osnet_sportsmot_state.pt'),offline_refinement=OFFLINE_REFINEMENT,
    train_games=['4','6'],val_games=['9'],regression_games=['8'],train_step=10,val_step=15,regression_step=25,
    ball_crops_per_clip=25,seed=42,imgsz=IMGSZ,device=TRAIN_DEVICES,batch=BATCH,workers=2,
    eval_device=0,eval_batch=2,train_hours=TRAIN_HOURS,early_stop_patience=PATIENCE,
    optimizer='AdamW',lr0=.001,weight_decay=.0005,mosaic=0.,mixup=0.,clean_final_minutes=20,
    smoke_only=SMOKE_ONLY,run_smoke=RUN_SMOKE,progress_seconds=5,snapshot_every=10,convergence_window=10,convergence_min_gain=.002,
    demo_clips=['SNMOT-139','SNMOT-136','SNMOT-145'],demo_frames=750,preview_frames=[0,254,500,651],
    candidate_conf=.05,nms_iou=.6,team_warmup_frames=100,ball_max_prediction_gap=5)
(ROOT/'input_paths.json').write_text(json.dumps(dict(train=TRAIN_ROOT,test=TEST_ROOT)))
folder=ROOT/'project_GPT/configs';folder.mkdir(parents=True,exist_ok=True)
'''+f'(folder/"botsort_local.yaml").write_text({(PROJECT/"configs/botsort_local.yaml").read_text()!r})'+'''
config_path=ROOT/(RUN_ID+'.json');config_path.write_text(json.dumps(config,indent=2))
sys.path.insert(0,str(RUNTIME))
from notebook_ui import NotebookUI
env=dict(os.environ,PYTHONPATH=str(RUNTIME),PYTHONUTF8='1',YOLO_AUTOINSTALL='False')
def run_worker(mode):
    ui=NotebookUI(ROOT,auto_download=AUTO_BROWSER_DOWNLOAD)
    with (run/'worker.log').open('a',encoding='utf-8',buffering=1) as log:
        process=subprocess.Popen([str(PYTHON),'-u',str(RUNTIME/'runner.py'),'--config',str(config_path),'--mode',mode],
            cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
        try:
            for line in process.stdout:
                log.write(line)
                if 'CVFB_EVENT::' in line:
                    try:ui.handle(json.loads(line.split('CVFB_EVENT::',1)[1]))
                    except Exception as error:print('Display issue; worker continues:',error)
                else:print(line,end='',flush=True)
            rc=process.wait()
        except KeyboardInterrupt:
            import signal
            os.killpg(process.pid,signal.SIGTERM);process.wait();raise
    if rc:raise RuntimeError('Worker failed; inspect '+str(run/'error.txt'))
''')
md('prepare-purpose','''
## 5. Kiểm tra trước train — xem ảnh thật và phân bố

Chưa train. Audit đọc annotation gốc toàn bộ các game đã chọn; kiểm tra ảnh trùng/blur trên
3 frame mỗi clip, chưa phải quét mọi ảnh. Box suy biến được ghi vào CSV và loại khi chuyển nhãn.
Các ảnh preview có ghi rõ ảnh gốc / GT, không phải prediction. Kiểm tra output rồi chạy tiếp.
''')
code('prepare',"run_worker('prepare')")
md('train-purpose','''
## 6. Train thẳng và tự test

Notebook này bỏ smoke theo cấu hình mặc định; vẫn kiểm tra CUDA/Input và đo baseline VAL trước main.
Main train dùng cả hai GPU; nếu thiếu RAM/VRAM sẽ báo hoặc giảm batch, không tự chạy CPU.
Nhánh bóng được khởi tạo từ best34: các lớp tương thích được chuyển trọng số, head P2/Detect mới
cần học. Không phải resume optimizer của model cũ. Patience dùng mAP bóng trên ảnh VAL đầy đủ.

Chọn model phụ chỉ khi ball AP50-95 tăng ít nhất 0.5 điểm phần trăm, F1 không giảm,
precision giảm không quá 3 điểm phần trăm ở ngưỡng VAL tối ưu F1 của từng model.
Đây là quy tắc phát triển; vẫn cần kiểm tra regression và clip mới. Hậu xử lý có gate riêng.
Snapshot mỗi 10 epoch và best_final được yêu cầu tải về browser; cần tab mở/cho phép multiple downloads.
Nếu browser chặn, tải trong Output. Mọi biểu đồ đều được tạo từ kết quả thực tế khi chạy.
''')
code('train',"run_worker('full')")
md('review-purpose','''
## 7. Đọc kết quả

`best_final.pt` là model bóng một lớp của lượt mới. Model người cũ nằm riêng;
`recommended_pipeline.json` mô tả có dùng bóng phụ hay không, không thể nhầm model bóng một lớp thành detector 4 lớp.
`failure_cases.csv` tách lỗi từng vai trò; ảnh cờ/trọng tài cần kiểm tra thủ công trước khi mining nhãn âm.
`ball_center_metrics.json` bổ sung tỷ lệ tâm bóng cách GT <=10 pixel ảnh gốc, giúp đọc lỗi jitter
trên box rất nhỏ; đây không phải AP và không thay quy tắc chọn checkpoint.
Chưa có phép thử chứng minh trọng tài tốt hơn: nhánh người giữ nguyên trọng số và detections.
Thủ môn chưa được tự gán đội: cần hiệu chỉnh sân/vị trí đội hoặc cấu hình thủ công; không đoán theo màu áo cầu thủ sân.
''')
code('review','''
from IPython.display import display,Image,Markdown,FileLink,Video
for relative in ['data_audit/audit.json','training_summary.json','stop_summary.json','ball_selection.json',
                 'offline_selection.json','recommended_pipeline.json']:
    path=run/relative
    if path.exists():display(Markdown('**'+relative+'**'));print(path.read_text())
for relative in ['visuals/convergence.png','evaluation/detector_diagnostics/failure_gallery.png']:
    path=run/relative
    if path.exists():display(Image(filename=str(path)))
for path in sorted((run/'evaluation').glob('*_ellipse.mp4')):display(FileLink(str(path)))
for path in sorted((run/'snapshots').glob('*.pt')):display(FileLink(str(path)))
bundle=ROOT.parent/'cvfootball_v7_results.zip'
if bundle.exists():display(FileLink(str(bundle)))
print('Videos:',run/'evaluation')
''')
md('recovery-purpose','''
## 8. Chạy lại test nếu train xong nhưng hậu xử lý lỗi

Cell dưới chỉ khai báo hàm; chưa thực thi gì. Gọi `evaluate_only()` trong cell mới khi cần.
Nó dùng checkpoint main đã có, không bắt đầu train lại và không tự thay model nguồn.
''')
code('recovery',"def evaluate_only():\n    run_worker('evaluate')")
md('sources','''
## Nguồn và giới hạn

- [Deep-EIoU](https://github.com/hsiangwei0903/Deep-EIoU): pretrained OSNet SportsMOT; chỉ lấy kiến trúc Torchreid MIT.
- [GTA-Link](https://github.com/sjc042/gta-link): ý tưởng nối tracklet offline; đây là bản thích nghi, chưa gồm splitter DBSCAN đầy đủ.
- [SoccerNet GameState](https://github.com/SoccerNet/sn-gamestate): học cách gom đội/vai trò theo tracklet và yêu cầu hiệu chỉnh sân. Không chép nguyên pipeline GPL vào các module trên.
- [SAHI](https://github.com/obss/sahi): đã thử slicing nhưng mẫu VAL có F1/precision kém hơn, không bật mặc định.
- P2 là cấu hình thử nghiệm dựa trên YOLO11 YAML của Ultralytics; chưa có kết quả train V7.

Không đảm bảo hết bỏ sót khi blur/occlusion; không thể sửa mọi detector miss bằng ReID.
Embedding SportsMOT có thể có overlap nguồn video chưa xác minh độc lập: số đo là regression phát triển,
không phải kết quả trên tập kiểm thử độc lập của challenge. Thu thêm clip mới để xác nhận khả năng tổng quát.
''')
notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3'),
    language_info=dict(name='python'),kaggle=dict(isGpuEnabled=True,isInternetEnabled=True,language='python')),cells=cells)
target=PROJECT/'notebooks/09_kaggle_v7_ball_and_pipeline_4h.ipynb'
target.write_text(json.dumps(notebook,ensure_ascii=False,indent=2),encoding='utf-8')
smoke=copy.deepcopy(notebook)
for cell in smoke['cells']:
    if cell['id']=='config':cell['source']=''.join(cell['source']).replace('SMOKE_ONLY=False','SMOKE_ONLY=True').replace("RUN_ID='v7_ball_p2_4h'","RUN_ID='v7_ball_p2_smoke'").splitlines(keepends=True)
(PROJECT/'notebooks/10_kaggle_v7_smoke.ipynb').write_text(json.dumps(smoke,ensure_ascii=False,indent=2),encoding='utf-8')
assets=DEST/'cvfootball_v7_assets.zip'
with zipfile.ZipFile(assets,'w',zipfile.ZIP_DEFLATED) as z:
    for name in hashes:z.write(PROJECT/'assets/models'/name,name)
    z.writestr('hashes.json',json.dumps(hashes,indent=2))
print(target,'| cells:',len(cells),'| assets:',assets.stat().st_size)
