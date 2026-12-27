"""Build a separate, documented four-hour fine-tune notebook; preserve V4 artifacts."""
from pathlib import Path
import ast
import copy
import json
import sys
import textwrap

PROJECT=Path(__file__).resolve().parents[1];DEST=PROJECT/'kaggle/v6'
DEST.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(PROJECT/'scripts'))
from kaggle_notebook_layout import build_cells

def change(source,old,new):
    if source.count(old)!=1:raise RuntimeError(f'Expected exactly one source anchor: {old[:100]}')
    return source.replace(old,new,1)

modules={name:(PROJECT/'kaggle/src'/name).read_text(encoding='utf-8')
         for name in ['cvfootball/data.py','cvfootball/pipeline.py','cvfootball/experiment.py',
                      'cvfootball/monitoring.py','cvfootball/distributed.py']}
modules['cvfootball/__init__.py']=''
modules['cvfootball/improvements.py']=(DEST/'improvements.py').read_text(encoding='utf-8')
modules['cvfootball/identity.py']=(PROJECT/'src/cvfootball/identity.py').read_text(encoding='utf-8')
modules['notebook_ui.py']=(PROJECT/'kaggle/notebook_ui.py').read_text(encoding='utf-8')
modules['runner.py']=(PROJECT/'kaggle/runner.py').read_text(encoding='utf-8')
modules['botsort_local.yaml']=(PROJECT/'configs/botsort_local.yaml').read_text(encoding='utf-8')

data=modules['cvfootball/data.py']
data=change(data,'spec = dict(version=1,','spec = dict(version=6,hard_frame_ratio=config.get("hard_frame_ratio",.25),seed=config["seed"],imgsz=config["imgsz"],')
data=change(data,'jobs, counts, classes, dropped = [], {}, {}, Counter()',
            'jobs, counts, classes, dropped = [], {}, {}, Counter()\n    hard_sampling=[]')
data=change(data,'            for frame in range(0, n, sampling[sub]):',
'''            frames=list(range(0,n,sampling[sub]))
            if sub=='train' and not smoke:
                from .improvements import select_train_frames
                frames,stats=select_train_frames(by_frame,n,sampling[sub],max(w,h),config['imgsz'],
                                                 config.get('hard_frame_ratio',.25),config['seed'])
                hard_sampling.append(dict(seq=seq,**stats))
            for frame in frames:''')
data=change(data,'result = dict(spec=spec, counts=counts,','result = dict(spec=spec, hard_sampling=hard_sampling, counts=counts,')
modules['cvfootball/data.py']=data

pipeline=modules['cvfootball/pipeline.py']
pipeline=change(pipeline,'        self.last_team[tid] = team',
'''        previous=self.last_team.get(tid)
        # A confident old team may be contradicted after a tracker mismatch.
        # Show unknown until five recent clean votes agree AND certainty >=.85,
        # rather than immediately showing the other team's color.
        if previous is not None and previous!=team:
            if certainty<.85 or len(history)<5 or any(t!=team for t,_ in list(history)[-5:]):
                return -1,certainty
        self.last_team[tid] = team''')
start=pipeline.index('    raw,byframe,features=[],{},[]',pipeline.index('def demo_clip('))
end=pipeline.index('    args=SimpleNamespace(',start)
old=pipeline[start:end]
new="""    if config.get('cached_raw_dir'):
        from .improvements import load_cached_detections
        raw,byframe,features=load_cached_detections(data,seq,n,config,output)
        detect_seconds=0.
    else:
"""+textwrap.indent(old,'    ')
pipeline=pipeline[:start]+new+pipeline[end:]
old='''    args=SimpleNamespace(**YAML.load(Path(config["workspace"])/"project_GPT/configs/botsort_local.yaml"))
    assert not args.with_reid, "This first local baseline explicitly uses GMC without an unvalidated ReID encoder"
    tracker=BOTSORT(args)'''
pipeline=change(pipeline,old,'''    from .identity import build_tracker
    tracker,encoder=build_tracker(config)''')
pipeline=change(pipeline,'tracks=tracker.update(Boxes(people,(h,w)).numpy(),img)',
'''embeddings=encoder.encode(img,people[:,:4]) if encoder is not None else None
            tracks=tracker.update(Boxes(people,(h,w)).numpy(),img,feats=embeddings)''')
pipeline=change(pipeline,'team_warmup_features=len(features),team_fit_ok=team.ok,scene_resets=scene,',
               'team_warmup_features=len(features),team_fit_ok=team.ok,scene_resets=scene,with_reid_actual=encoder is not None,')
pipeline=pipeline.replace('# ReID đang tắt. Cầu thủ che khuất lâu vẫn có thể đổi ID; không hứa tracker luôn phục hồi được.',
    '# ReID được kiểm tra trước train, chọn trên VAL. Che khuất lâu/áo giống nhau vẫn có thể đổi ID.')
modules['cvfootball/pipeline.py']=pipeline

experiment=modules['cvfootball/experiment.py']
experiment=change(experiment,'print("Smoke OOM at batch4, trying batch2 in a fresh model",flush=True)',
                  'print(f"Smoke OOM at total batch {batch}; retry total batch 2 in a fresh model",flush=True)')
experiment=change(experiment,'row=dict(subset=subset,interpretation=interpretation,',
                  'row=dict(model="fine_tuned_best" if not demo_limit else "smoke",subset=subset,interpretation=interpretation,')
experiment=change(experiment,'hsv_h=.015, hsv_s=.5, hsv_v=.3, fliplr=.5, close_mosaic=0,',
'''hsv_h=config.get('hsv_h',.005), hsv_s=config.get('hsv_s',.25), hsv_v=config.get('hsv_v',.2),
                      scale=config.get('scale',.15), translate=.05, degrees=0., shear=0., perspective=0.,
                      warmup_epochs=1., warmup_bias_lr=.001, cos_lr=True, lrf=.1,
                      fliplr=.5, close_mosaic=0,''')
experiment=change(experiment,'            best,training=self.train(yaml,self.config["batch"])',
'''            from .improvements import reference_validation
            from .identity import prepare_reid
            prepare_reid(self.config,self.run)
            reference_validation(self.config,yaml,self.run)
            best,training=self.train(yaml,self.config["batch"])''')
experiment=change(experiment,'        thresholds=threshold_report(raw,gt,output)',
'''        thresholds=threshold_report(raw,gt,output)
        if not demo_limit:
            from .improvements import failure_report,failure_gallery,recommend_checkpoint
            failure_report(raw,gt,thresholds,output)
            try:failure_gallery(self.config,output)
            except Exception as error:emit('notice',message=f'Failure CSV đã lưu; gallery lỗi: {error}')
            recommendation=recommend_checkpoint(self.config,self.run,output)
            atomic_json(output/'render_model.json',recommendation)
            del model
            import gc,torch
            gc.collect();torch.cuda.empty_cache()
            model=YOLO(recommendation['path'])
            # If the original checkpoint won, select its operating thresholds on VAL too.
            if recommendation['recommended_source']=='original_best':
                chosen=output/'recommended_detector';chosen.mkdir(exist_ok=True)
                selected_raw,selected_gt=raw_split(model,Path(data_yaml).parent,'val',self.config,chosen)
                thresholds=threshold_report(selected_raw,selected_gt,chosen)''')
experiment=change(experiment,'        results=[]\n        clips=',
'''        results=[]
        if not demo_limit:
            from .improvements import choose_tracker_on_val
            selection=choose_tracker_on_val(model,data,self.config,manifest,self.run,thresholds)
            self.config=dict(self.config,with_reid=selection['with_reid'])
        clips=''')
experiment=change(experiment,'                result["model"]="new_kaggle"',
'''                result["model"]='smoke' if demo_limit else recommendation['recommended_source']
                result['variant']='selected_on_val'
                if not demo_limit and selection['with_reid']:
                    # Same detector boxes, alternative association: a true tracker-only A/B.
                    baseline_dir=output/'tracker_baseline';baseline_dir.mkdir(exist_ok=True)
                    baseline=demo_clip(model,data,seq,dict(self.config,with_reid=False,cached_raw_dir=str(output)),
                                       baseline_dir,thresholds)
                    baseline.update(model=recommendation['recommended_source'],variant='no_reid_same_detections')
                    results.append(baseline)''')
experiment=change(experiment,'        (self.run/"REPORT.md").write_text("\\n".join(lines),encoding="utf-8")',
'''        for name in ['checkpoint_recommendation.json','tracker_selection.json','reid_preflight.json']:
            if (self.run/name).exists():
                lines.extend(['',name,'','```json',(self.run/name).read_text(),'```'])
        lines.extend(['','Train dùng hard-frame sampling ở TRAIN, không sửa VAL/regression.',
                      'Fine-tune mới từ best cũ, optimizer/epoch mới; không resume optimizer của lượt 54 epoch.',
                      'Model/track được chọn trên VAL; khuyến nghị chỉ trong phạm vi split phát triển này.'])
        (self.run/"REPORT.md").write_text("\\n".join(lines),encoding="utf-8")''')
modules['cvfootball/experiment.py']=experiment

runner=modules['runner.py']
runner=change(runner,"    videos=root/'videos'",'''    try:
        from cvfootball.improvements import encode_viewing_copies
        encode_viewing_copies(config,run)
    except Exception as error:
        print('H.264 preview conversion failed; original MP4/checkpoints are preserved:',error,flush=True)
    videos=root/'videos' ''')
runner=change(runner,"        shutil.copy2(source,staged);os.replace(staged,videos/source.name)",
'''        shutil.copy2(source,staged);os.replace(staged,videos/source.name)
        preview=evaluation/f'{seq}_preview.mp4'
        if preview.exists() and preview.stat().st_mtime_ns>=source.stat().st_mtime_ns:
            shutil.copy2(preview,videos/preview.name)''')
runner=change(runner,"    if not Path(config['model_init']).exists():\n        print('Tải pretrained YOLO11s từ COCO...',flush=True)\n        model=YOLO('yolo11s.pt');del model;gc.collect()",
'''    from cvfootball.improvements import validate_checkpoint
    validate_checkpoint(config['model_init'],config.get('source_sha256'))''')
runner=change(runner,'        from cvfootball.monitoring import build_data_preview',
'''        from cvfootball.monitoring import build_data_preview
        from cvfootball.improvements import validate_checkpoint
        from cvfootball.identity import prepare_reid
        validate_checkpoint(config['model_init'],config.get('source_sha256'))
        prepare_reid(config,run)''')
runner=runner.replace("'cvfootball_results.zip'","'cvfootball_v6_results.zip'")
modules['runner.py']=runner

monitoring=modules['cvfootball/monitoring.py']
monitoring=change(monitoring,"    axes[1,0].set_title('Validation mAP — higher is better');",
'''    reference_path=Path(path).parent.parent/'reference_validation/metrics.json'
    if reference_path.exists():
        reference=json.loads(reference_path.read_text())
        axes[1,0].axhline(reference['mAP50_95'],linestyle='--',color='black',label='Original best VAL mAP50-95')
    axes[1,0].set_title('Validation mAP — higher is better');''')
modules['cvfootball/monitoring.py']=monitoring

template=(PROJECT/'kaggle/cell_template.py').read_text(encoding='utf-8')
template=template.replace('# RUNTIME_BOOTSTRAP_HELPER',(PROJECT/'kaggle/runtime_bootstrap.py').read_text(encoding='utf-8'))
template=template.replace('kaggle_yolo11s_1280_4h_4roles_2gpu_v5','finetune_best34_4h_2gpu_v6')
template=template.replace('BATCH = 16','BATCH = 24').replace('# Batch TỔNG: DDP chia 8 ảnh/GPU, không phải 16/GPU.',
    '# Batch TỔNG: 12 ảnh/GPU. Smoke/OOM giảm batch, không ép đầy VRAM.')
template=template.replace('EVAL_BATCH = 4','EVAL_BATCH = 2')
template=template.replace("'tabulate','tzdata']","'tabulate','tzdata','imageio-ffmpeg==0.6.0']")
template=change(template,'DEMO_FRAMES = 750', '''DEMO_FRAMES = 750
# Fine-tune từ model đã học; không dùng resume=True của lượt cũ.
SOURCE_CHECKPOINT = ""  # Để trống: tìm đúng best.pt theo SHA256 trong Input/Output.
SOURCE_SHA256 = "7e59027f3cc1e270292fb12bfb52a6879331dc35eb50dbf583f73a4e4280703e"
LR0 = .001             # SGD lr cũ .01 → .001: điều chỉnh nhẹ trọng số đã học.
MOSAIC = 0.0           # Giữ kích thước bóng/đội hình thật ở lượt fine-tune này.
HARD_FRAME_RATIO = .25 # Thêm tối đa 25% frame TRAIN khó, không lặp file hay sửa VAL.
WITH_REID = True       # Ứng viên; smoke trước train, chỉ dùng cuối khi qua đối chiếu VAL.
REID_BATCH = 16        # Giới hạn batch crop độc lập với batch detector; chống OOM.
''')
template=template.replace("ROOT=Path('/kaggle/working/cvfootball_gpt')","ROOT=Path('/kaggle/working/cvfootball_gpt_v6')")
template=template.replace("RUNTIME=Path('/kaggle/working/cvfootball_runtime')","RUNTIME=Path('/kaggle/working/cvfootball_runtime_v6')")
template=change(template,"subprocess.run([str(PYTHON),'-c',runtime_probe],check=True)",
'''subprocess.run([str(PYTHON),'-c',runtime_probe],check=True)
# ReID là thành phần tùy chọn. Cài tách biệt: lỗi ORT không được phá detector train.
if WITH_REID:
    numpy_version=subprocess.check_output([str(PYTHON),'-c',
        'import importlib.metadata;print(importlib.metadata.version("numpy"))'],text=True).strip()
    reid_constraints=RUNTIME/'reid_constraints.txt'
    reid_constraints.write_text(torch_constraints.read_text()+'numpy=='+numpy_version+'\\n')
    ort_package='onnxruntime-gpu==1.26.0' if sys.version_info >= (3,14) else 'onnxruntime-gpu==1.23.2'
    ort_command=[str(PYTHON),'-m','pip','install','--only-binary=:all:',
                 '-c',str(reid_constraints),ort_package]
    try:
        subprocess.run([*ort_command,'--dry-run','--report',str(RUNTIME/'reid_dependency_plan.json')],check=True,env=pip_env)
        subprocess.run(ort_command,check=True,env=pip_env)
    except subprocess.CalledProcessError as error:
        print('Cài ReID không thành công; core runtime đã OK. Preflight sẽ ghi lỗi và dùng tracker baseline:',error,flush=True)
''')
template=change(template,"model_init=str(ROOT/'yolo11s.pt')","model_init=str(SOURCE_MODEL)")
template=change(template,"optimizer='SGD',lr0=.01,weight_decay=.0005,mixup=0.,mosaic=.5,clean_final_minutes=30,",
'''optimizer='SGD',lr0=LR0,weight_decay=.0005,mixup=0.,mosaic=MOSAIC,clean_final_minutes=30,
    hsv_h=.005,hsv_s=.25,hsv_v=.2,scale=.15,hard_frame_ratio=HARD_FRAME_RATIO,source_sha256=SOURCE_SHA256,source_epoch=34,
    reid_model=str(ROOT/'models/yolo26n-reid.onnx'),reid_batch=REID_BATCH,
    reid_proximity_thresh=.3,reid_appearance_thresh=.9,tracker_val_clips=2,tracker_val_frames=300,
    recommend_min_gain=.001,max_class_ap_drop=.01,''')
template=template.replace("tracker='botsort',with_reid=False","tracker='botsort',with_reid=WITH_REID")
template=template.replace("label_schema='four_roles_shared_person_tracking_v4'","label_schema='four_roles_shared_person_tracking_v6'")

for name,source in modules.items():
    if name.endswith('.py'):ast.parse(source,filename=name)
    target=DEST/'src'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(source,encoding='utf-8')
cells=build_cells(template,modules)
for cell in cells:
    content=''.join(cell['source'])
    content=content.replace('/kaggle/working/cvfootball_runtime/','/kaggle/working/cvfootball_runtime_v6/')
    content=content.replace('/cvfootball_runtime/','/cvfootball_runtime_v6/')
    content=content.replace('cvfootball_results.zip','cvfootball_v6_results.zip')
    if cell['cell_type']=='markdown':
        content=content.replace('batch tổng 16 (=8/GPU)','batch tổng 24 (=12/GPU)')
        content=content.replace('`BATCH=16` là tổng cả hai GPU (=8 ảnh/GPU)','`BATCH=24` là tổng cả hai GPU (=12 ảnh/GPU)')
        content=content.replace('batch tổng 16 → 8 → 4','batch tổng 24 → 12 → 6')
        content=content.replace('ReID hiện tắt','ReID là ứng viên, chọn trên VAL').replace('pretrained YOLO11s COCO','best.pt epoch 34 đã train')
        content=content.replace('Mosaic','Mosaic').replace('mosaic dự kiến tắt trong 30 phút cuối','mosaic đã tắt từ đầu lượt fine-tune')
        content=content.replace('DDP chia batch tổng 16','DDP chia batch tổng 24')
    cell['source']=content.splitlines(keepends=True)

def markdown(identity,text):return dict(cell_type='markdown',id=identity,metadata={},source=textwrap.dedent(text).strip().splitlines(keepends=True))
def code(identity,text):
    text=textwrap.dedent(text).strip()+'\n'
    ast.parse(text.partition('\n')[2] if text.startswith('%%writefile ') else text,filename=identity)
    return dict(cell_type='code',id=identity,metadata={},source=text.splitlines(keepends=True),outputs=[],execution_count=None)

cells[0]=markdown('overview', '''
# CV Football V6 — fine-tune best.pt tối đa 4 giờ, kiểm tra lỗi detector và ID

Giữ 4 lớp `player / goalkeeper / referee / ball`, dùng **best.pt epoch 34** đã chọn.
Đây là lượt fine-tune mới với optimizer và epoch mới, không nối optimizer của lượt 54 epoch.
Train DDP trên **2 GPU T4**, batch tổng 24 (12/GPU), 1280 px, SGD lr=.001,
patience 20, tối đa 4 giờ main train. Chuẩn bị/smoke/đánh giá nằm ngoài 4 giờ.
Early stopping có thể kết thúc trước 4 giờ. Không có Codex vẫn chạy và tự test sau train.

| Thay đổi | Vì sao | Cách kiểm chứng |
|---|---|---|
| LR .01 → .001, warmup ngắn, cosine | Fine-tune nhẹ model đã học, giảm nguy cơ phá trọng số | So VAL model cũ/mới |
| Mosaic .5 → 0, scale .15, HSV nhẹ | Bóng vốn nhỏ; giữ cảnh sân và màu áo gần thực tế | AP bóng/GK, ảnh FP/FN |
| Thêm <=25% frame TRAIN có box chồng lấp/bóng nhỏ | Tăng tiếp xúc ca khó, giữ mẫu nền và split trận | Manifest số frame thêm, phân bố lớp |
| Encoder ReID 512 chiều, crop batch<=16 | So ngoại hình khi ghép track; train detector không học ID riêng | A/B cùng detection, IDF1/IDSW/recall |
| Đổi đội cần 5 phiếu sạch + độ chắc chắn >=.85 | Hạn chế đổi màu sau crop che khuất; chưa chắc thì xám | Team accuracy và unknown coverage cùng báo |
| Chọn có/không ReID trên 2 clip VAL | Encoder mới không mặc nhiên tốt với áo giống nhau | tracker_validation/comparison.csv |
| So best mới với model cũ, giữ recommended.pt | Fine-tune 4 giờ có thể không cải thiện; không chấp nhận lớp nào giảm AP >1 điểm % | checkpoint_recommendation.json |
| CSV lỗi/ảnh lỗi riêng 4 lớp | Player đông có thể che điểm yếu bóng/GK/cờ biên | failure_summary/gallery, per-class AP |

Game 9 dùng validation; game 8 và ba demo đã được xem trước nên là **regression phát triển**.
Chưa có held-out cuối cùng, chưa có tọa độ mét, possession hay việt vị. Không hứa ReID loại hết ID switch.
Nhãn video chỉ số ID trên đầu, không nền/viền; vòng màu dưới chân biểu diễn đội/vai trò.

**Trước khi Run All:** bật GPU T4 x2, Internet ON, gắn dataset và upload best.pt từ lượt trước
thành một Kaggle Input. Notebook tìm đúng SHA256, không thay bằng COCO/smoke khi thiếu.
Download browser mỗi 10 epoch được yêu cầu; phải giữ tab mở và cho phép tải nhiều file.
Kaggle/browser có thể chặn, nhưng snapshot vẫn lưu trong Output.

Nguồn: [Ultralytics train settings](https://docs.ultralytics.com/usage/cfg/),
[Tracking/ReID](https://docs.ultralytics.com/modes/track/),
[Deep-EIoU cho thể thao](https://arxiv.org/abs/2306.13074).
''')

find_model=code('find-source-model', '''
# Chỉ tìm model đã chọn; không lấy nhầm best của smoke hay COCO.
import hashlib
def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()
if SOURCE_CHECKPOINT:
    candidates=[Path(SOURCE_CHECKPOINT)]
else:
    candidates=list(Path('/kaggle/input').rglob('*.pt'))
    previous=Path('/kaggle/working/cvfootball_gpt/project_GPT/runs')
    if previous.exists():candidates+=list(previous.glob('*/train/weights/best.pt'))
matches=[p for p in candidates if p.is_file() and file_sha256(p)==SOURCE_SHA256]
if not matches and not SOURCE_CHECKPOINT:
    # Some uploads keep the provided ZIP instead of expanding its contents.
    # Read only the expected model entry into a fixed output path.
    import zipfile
    for archive_path in Path('/kaggle/input').rglob('best_epoch34_kaggle_input.zip'):
        with zipfile.ZipFile(archive_path) as archive:
            if 'best.pt' not in archive.namelist():continue
            payload=archive.read('best.pt')
        if hashlib.sha256(payload).hexdigest()!=SOURCE_SHA256:continue
        extracted=ROOT/'models/source_best.pt';extracted.parent.mkdir(parents=True,exist_ok=True)
        extracted.write_bytes(payload);matches.append(extracted)
        print('Đọc checkpoint đúng SHA256 từ ZIP:',archive_path)
        break
if not matches:
    print('Các .pt hiện có:',[str(p) for p in candidates])
    raise FileNotFoundError('Gắn best.pt epoch 34 vào Kaggle Input trước. Nếu dùng model khác, sửa cả SOURCE_CHECKPOINT và SOURCE_SHA256 chủ động.')
SOURCE_MODEL=sorted(matches,key=lambda p:str(p))[0]
print('Fine-tune source:',SOURCE_MODEL)
print('SHA256:',SOURCE_SHA256)
''')
index=next(i for i,c in enumerate(cells) if c['id']=='install')
cells[index:index]=[markdown('explain-find-source', '## Chọn checkpoint fine-tune\n\nĐầu vào: best.pt đã upload. Đầu ra: SOURCE_MODEL xác thực bằng hash. Chưa train.'),find_model]
cells.insert(index,markdown('prior-tracker-evidence', '''
## Bằng chứng từ lượt cũ — không phải kết quả V6 chưa chạy

Thử cùng detection, 750 frame/clip, tái tạo đúng ID baseline:

| Clip | BoT-SORT IDF1 / IDSW | TrackTrack motion | Encoder ReID thử |
|---|---|---|---|
| SNMOT-139 | 59.07% / 68 | 59.14% / 63 | 60.28% / 92 |
| SNMOT-136 | 68.80% / 53 | 71.58% / 49 | 69.35% / 54 |
| SNMOT-145 | 58.79% / 99 | 60.89% / 114 | 57.94% / 108 |

ReID không mặc nhiên tốt hơn; generic appearance vẫn khó phân biệt áo giống nhau.
Các clip này đã xem để phát triển. V6 chọn checkpoint/ngưỡng/tracker bằng VAL,
giữ model cũ nếu fine-tune chưa đạt, không đổi tên ID cho có vẻ ổn định.
'''))
index=next(i for i,c in enumerate(cells) if c['id']=='module-experiment')
cells[index:index]=[
 markdown('explain-improvements','## Module cải tiến sampling và đánh giá\n\nGhi code chọn frame TRAIN khó, kiểm tra checkpoint, đo VAL cũ, chẩn đoán FP/FN và chọn tracker trên VAL. Chưa train.'),
 code('module-improvements','%%writefile /kaggle/working/cvfootball_runtime_v6/cvfootball/improvements.py\n'+modules['cvfootball/improvements.py']),
 markdown('explain-identity','## Module ReID riêng cho tracking\n\nEncoder ONNX chính thức dùng ảnh crop người, cho embedding 512 chiều, crop batch tối đa 16. Không train ReID trong 4 giờ detector. Kiểm tra CUDA trước train; nếu ReID lỗi, lưu lý do rõ ràng rồi dùng baseline. Không phá lượt train vì tính năng tùy chọn.'),
 code('module-identity','%%writefile /kaggle/working/cvfootball_runtime_v6/cvfootball/identity.py\n'+modules['cvfootball/identity.py'])]
for cell in cells:
    if cell['id']=='runtime-config':
        content=''.join(cell['source']).replace("'cvfootball/experiment.py', 'cvfootball/distributed.py', 'notebook_ui.py', 'runner.py'",
            "'cvfootball/experiment.py', 'cvfootball/distributed.py', 'cvfootball/improvements.py', 'cvfootball/identity.py', 'notebook_ui.py', 'runner.py'")
        cell['source']=content.splitlines(keepends=True)
    if cell['id']=='explain-train':cell['source']=markdown('x', '''
## Train 4 giờ và tự đánh giá sau train

Cell sau: smoke kỹ thuật trên 2 GPU → đo detector cũ trên VAL → fine-tune tối đa 4 giờ
→ AP từng lớp, chẩn đoán FP/FN → so model cũ/mới trên VAL → chọn có/không ReID trên VAL
→ render 3 clip regression bằng detector/tracker được chọn. Training 4 giờ không gồm các bước khác.
`best.pt` là best của lượt fine-tune; `recommended.pt` có thể giữ model cũ nếu VAL chưa tiến bộ.
Không dùng regression để chọn checkpoint/ngưỡng/tracker. Kiểm tra `render_model.json` và `tracker_selection.json`.
''')['source']
cells.extend([
markdown('explain-v6-reports','## Đọc kết quả cải tiến\n\nMỗi báo cáo dùng số đo thật của lượt chạy. Không có biểu đồ giả. Kiểm tra detector, danh tính và phân đội riêng.'),
code('review-v6', '''
from IPython.display import display,Image,Markdown,FileLink
for relative in ['reference_validation/metrics.json','checkpoint_recommendation.json','tracker_selection.json','reid_preflight.json']:
    path=run/relative
    if path.exists():display(Markdown('**'+relative+'**'));print(path.read_text())
for relative in ['evaluation/failure_summary.csv','tracker_validation/comparison.csv','evaluation/tracking_comparison.csv']:
    path=run/relative
    if path.exists():
        import csv
        with path.open() as stream:rows=list(csv.DictReader(stream))
        display(Markdown('**'+relative+'**'));display(rows);display(FileLink(str(path)))
for relative in ['evaluation/validation_failure_gallery.png','visuals/convergence.png']:
    path=run/relative
    if path.exists():display(Image(filename=str(path)))
recommended=run/'snapshots/recommended.pt'
if recommended.exists():display(FileLink(str(recommended)))
print('Video đã chọn:',ROOT/'videos')
for video in sorted((ROOT/'videos').glob('*_preview.mp4')):display(FileLink(str(video)))
print('A/B tracker nếu ReID được chọn:',run/'evaluation/tracker_baseline')
print('Bundle kết quả:',ROOT.parent/'cvfootball_v6_results.zip')
''')])

notebook=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'name':'python3','display_name':'Python 3'},
    'language_info':{'name':'python'},'kaggle':{'isGpuEnabled':True,'isInternetEnabled':True,'language':'python'}},cells=cells)
for cell in cells:
    if cell['cell_type']=='code':
        content=''.join(cell['source']);ast.parse(content.partition('\n')[2] if content.startswith('%%writefile ') else content,filename=cell['id'])
target=PROJECT/'notebooks/06_kaggle_finetune_best34_4h_v6.ipynb'
target.write_text(json.dumps(notebook,ensure_ascii=False,indent=2),encoding='utf-8')
smoke=copy.deepcopy(notebook)
for cell in smoke['cells']:
    if cell['id']=='config':cell['source']=''.join(cell['source']).replace('SMOKE_ONLY = False','SMOKE_ONLY = True').replace('finetune_best34_4h_2gpu_v6','finetune_best34_2gpu_smoke_v6').splitlines(keepends=True)
(PROJECT/'notebooks/07_kaggle_finetune_smoke_v6.ipynb').write_text(json.dumps(smoke,ensure_ascii=False,indent=2),encoding='utf-8')
print(target)
print('Cells:',len(cells),'| code:',sum(c['cell_type']=='code' for c in cells),'| source syntax OK')
