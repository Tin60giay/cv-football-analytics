from pathlib import Path
import ast
import base64
import hashlib
import json
import shutil
import textwrap
import zipfile
import zlib

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
PREVIOUS=HERE.parent/'soccernet_checkpoint_eval'
OUTPUT=PROJECT/'notebooks/14_soccernet_finetune_yolo26s_m_20epochs.ipynb'


def assets():
    target=HERE/'asset_index.json'
    if not target.exists():
        index=json.loads((PREVIOUS/'asset_index.json').read_text(encoding='utf-8'))
        index['checkpoints']={k:v for k,v in index['checkpoints'].items() if k in ['yolo26s','yolo26m']}
        dataset=PROJECT/'datasets/soccernet_/c8855698dee5'
        manifest=json.loads((dataset/'manifest.json').read_text(encoding='utf-8'))
        index['split_spec']={k:manifest['spec'][k] for k in ['train_games','val_games','regression_games']}
        index['counts']['train']=5025
        counts={str(i):0 for i in range(4)}
        remap={0:2,1:1,2:3,3:0}
        for i,image in enumerate(sorted((dataset/'images/train').glob('*.jpg'))):
            seq,frame=image.stem.split('_')
            with image.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
            index['files'].append({'path':'dataset/images/train/'+image.name,'bytes':image.stat().st_size,'sha256':sha,'source':f'{seq}/img1/{frame}.jpg'})
            label=dataset/'labels/train'/(image.stem+'.txt')
            lines=[]
            for line in label.read_text().splitlines():
                if not line.strip():continue
                fields=line.split();cls=remap[int(fields[0])];counts[str(cls)]+=1;fields[0]=str(cls);lines.append(' '.join(fields))
            data=('\n'.join(lines)+'\n').encode()
            index['files'].append({'path':'dataset/labels/train/'+label.name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'embedded':base64.b64encode(data).decode()})
            if (i+1)%1000==0:print('Train index:',i+1,'/5025',flush=True)
        index['instances']['train']=counts
        target.write_text(json.dumps(index,separators=(',',':')),encoding='utf-8')
    old_manifest=json.loads((PROJECT/'outputs/yolo26_round1_review_20261015/original/evidence/dataset_manifest.json').read_text(encoding='utf-8'))
    rows=[]
    bundle=HERE/'v10_eval_62_images.zip'
    with zipfile.ZipFile(HERE/'roboflow_v10_source.zip') as source, zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_STORED) as out:
        for row in old_manifest['files']:
            if row['split'] not in ['valid','test']:continue
            split='val' if row['split']=='valid' else 'test'
            for kind,field,ext in [('images','image_sha256','.jpg'),('labels','label_sha256','.txt')]:
                filename=Path(row['name']).stem+ext
                data=source.read(row['split']+'/'+kind+'/'+filename)
                sha=hashlib.sha256(data).hexdigest()
                assert sha==row[field],filename
                member=f'{kind}/{split}/{filename}'
                out.writestr(member,data)
                rows.append({'path':member,'bytes':len(data),'sha256':sha})
        manifest={'dataset_fingerprint':old_manifest['dataset_fingerprint'],'names':['ball','goalkeeper','player','referee'],
                  'counts':{'val':43,'test':19},'files':rows}
        out.writestr('v10_eval_manifest.json',json.dumps(manifest,indent=2))
    print('V10 eval bundle:',bundle.stat().st_size,flush=True)


def build():
    assets()
    for name in ['render_helpers.py','team_classifier.py','SPORTS_LICENSE']:
        shutil.copy2(PREVIOUS/name,HERE/name)
    shutil.copy2(PREVIOUS/'evaluate.py',HERE/'evaluation_support.py')
    # Match before/after outputs without propagating baseline's "not computed" tracking note.
    helper=(HERE/'render_helpers.py').read_text(encoding='utf-8').replace('Ground truth bundled; IDF1/HOTA not computed in this notebook.','Supplementary IDF1/ID switches are computed from CSV and GT after video; HOTA not computed.')
    (HERE/'render_helpers.py').write_text(helper,encoding='utf-8')
    requirements=(PREVIOUS/'requirements.txt').read_text()+'motmetrics==1.4.0\nnumba==0.61.2\nllvmlite==0.44.0\npynndescent==0.5.13\n'
    (HERE/'requirements.txt').write_text(requirements)
    baselines={}
    new=PROJECT/'outputs/soccernet_checkpoint_review_20261016/original'
    old=PROJECT/'outputs/yolo26_round1_review_20261015/original'
    tracking=json.loads((new.parent/'review_analysis.json').read_text(encoding='utf-8'))['tracking_diagnostic']
    for name in ['yolo26s','yolo26m']:
        old_records=json.loads((old/f'models/{name}/evaluation.json').read_text())
        baselines[name]={'v10':{s:next(r for r in old_records if r['head']=='nms' and r['split']==s) for s in ['val','test']},
                         'soccernet':{s:json.loads((new/f'models/{name}/{s}_metrics.json').read_text()) for s in ['val','test']},
                         'tracking_diagnostic':next(r for r in tracking if r['model']==name),
                         'benchmark':json.loads((new/f'models/{name}/benchmark.json').read_text())}
    (HERE/'baselines.json').write_text(json.dumps(baselines,indent=2),encoding='utf-8')
    names=['runner.py','evaluation_support.py','render_helpers.py','team_classifier.py','tracking_metrics.py','requirements.txt','asset_index.json','baselines.json','SPORTS_LICENSE']
    payload={name:base64.b64encode(zlib.compress((HERE/name).read_bytes(),9)).decode() for name in names}
    cells=[]
    def md(s):cells.append(dict(cell_type='markdown',metadata={},source=textwrap.dedent(s).strip()+'\n'))
    def code(s):cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=textwrap.dedent(s).strip()+'\n'))
    md('''
    # SoccerNet: fine-tune YOLO26s + YOLO26m — 20 epoch, 2 GPU

    **Kaggle Settings: GPU T4 ×2, Internet ON.** Giữ dataset **CVFB SoccerNet Tracking** và hai Model Inputs cũ.
    **Thêm `v10_eval_62_images.zip` (~14 MB) vào Input**, rồi Run All. Không cần Roboflow/API key.

    Khởi tạo từ đúng `best.pt` V10 của bạn, **optimizer mới**. S → GPU vật lý 0, M → GPU vật lý 1.
    Cả hai cùng batch 6, ảnh 1280, AdamW LR 0.0005, seed 42, 20 epoch; chọn best theo validation game 9.
    Train **5.025 ảnh** game 4/6/7/11; val **1.000 ảnh** game 9; regression **570 ảnh** game 8.
    Game 8 đã dùng trước, không phải test cuối chưa từng dùng. Nhãn đổi đúng ID, giữ nguyên tọa độ.

    Sau train: đánh giá lại **SoccerNet + V10** bằng NMS/FP32/batch1, so trước/sau theo số đã xác minh.
    Xuất PR/F1/confusion matrices, đường cong train, bảng/biểu đồ, trọng số và **6 video ×30 giây**:
    vòng chân, ID trên đầu, màu đội, bóng vàng. Chấm bổ sung IDF1/ID switches trên ba clip có GT.
    Cell cuối đóng ZIP, thử tải tự động và có link dự phòng.

    Lưu full checkpoint mỗi epoch; snapshot mỗi 5 epoch nằm trong Output. ZIP chứa best/last/full resume mới nhất.
    Nếu Kaggle ngắt trong kế hoạch 20 epoch, có thể resume; đây không phải thao tác tự mở rộng đợt 20 thành 50 epoch.
    Có thể chạy cell ZIP cuối để lấy kết quả một phần và log nếu một worker lỗi.
    ''')
    code('''
    from pathlib import Path
    import os, sys, subprocess, json, shutil, time, zipfile, hashlib
    RUN_NAME = 'soccernet_finetune20_seed42'
    ROOT = Path('/kaggle/working') / RUN_NAME
    EPOCHS = 20
    BATCH_PER_MODEL = 6
    EVALUATE_V10 = True
    MAKE_VIDEOS = True
    RESUME_INTERRUPTED = True
    RESUME_RESULTS = None  # tùy chọn: đường dẫn ZIP kết quả của CHÍNH lượt này đã gắn lại vào Input
    CONFIG = {
        'run_name':RUN_NAME,
        'input_root':'/kaggle/input',
        'model_paths':{
            'yolo26s':'/kaggle/input/models/tun1kit/yolo26s-fuutbull/pytorch/default/1',
            'yolo26m':'/kaggle/input/models/tun1kit/yolo26m-fuutbull/pytorch/default/1',
        },
        'epochs':EPOCHS,'batch':BATCH_PER_MODEL,'imgsz':1280,'lr0':0.0005,'seed':42,
        'workers':2,'save_every':5,'resume_interrupted':RESUME_INTERRUPTED,
        'evaluate_v10':EVALUATE_V10,'make_videos':MAKE_VIDEOS,
        'videos':['SNMOT-136','SNMOT-139','SNMOT-145'],'video_seconds':30,
        'output_max_width':1280,'video_head':'nms','inference_half':True,
        'person_conf':.25,'ball_conf':.15,'warmup_frames':10,'benchmark_frames':120,
        'calibration_seconds':15,'calibration_sample_frames':12,'calibration_max_crops':300,
        'team_refresh_frames':50,'protocol_version':1,
    }
    ROOT.mkdir(parents=True,exist_ok=True)
    if RESUME_RESULTS:
        if (ROOT/'config.json').exists():
            raise RuntimeError('ROOT đã có kết quả. Đặt RESUME_RESULTS=None để dùng cache hiện tại.')
        with zipfile.ZipFile(RESUME_RESULTS) as archive:
            saved=json.loads(archive.read('config.json'))
            compare=lambda c:{k:v for k,v in c.items() if k!='resume_interrupted'}
            if compare(saved)!=compare(CONFIG):raise RuntimeError('Config ZIP khác kế hoạch này; giữ nguyên config để resume.')
            inventory=json.loads(archive.read('output_manifest.json'))
            for row in inventory:
                target=(ROOT/row['path']).resolve()
                if not target.is_relative_to(ROOT.resolve()) or '\\\\' in row['path']:raise ValueError('Unsafe ZIP path')
                data=archive.read(row['path'])
                if len(data)!=row['bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError('Resume ZIP hash mismatch')
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        print('Đã phục hồi checkpoint/log từ ZIP; dataset vẫn đọc từ Input.')
    config_path=ROOT/'config.json'
    if config_path.exists():
        previous=json.loads(config_path.read_text())
        compare=lambda c:{k:v for k,v in c.items() if k!='resume_interrupted'}
        if compare(previous)!=compare(CONFIG):raise RuntimeError('Đổi RUN_NAME khi đổi kế hoạch train, batch hoặc dataset.')
    for folder in ['code','logs','evidence','models','report','assets','runtime/coordinator']:
        (ROOT/folder).mkdir(parents=True,exist_ok=True)
    config_path.write_text(json.dumps(CONFIG,indent=2),encoding='utf-8')
    print('Output:',ROOT)
    subprocess.run(['nvidia-smi'],check=True)
    ''')
    code('import base64, zlib\nPAYLOAD = '+repr(payload)+'''
for name,encoded in PAYLOAD.items():
    (ROOT/'code'/name).write_bytes(zlib.decompress(base64.b64decode(encoded)))
print('Runner, nhãn/hash train và số liệu baseline đã ghi đủ trước khi chạy.')
''')
    md('''
    ## 1. Môi trường riêng và dữ liệu

    Tái sử dụng môi trường Python 3.11 của notebook đánh giá nếu còn trong session.
    Torch 2.6.0 CUDA12.4 / Ultralytics 8.4.174 cố định. Hai worker có config riêng trước import Torch.
    Đọc SoccerNet từ các ZIP hoặc thư mục SNMOT đã gắn; chỉ lấy ảnh cần thiết, không tải lại cả bộ.
    Prefetch AMP-check YOLO26n và SigLIP một lần; YOLO26n chỉ phục vụ kiểm tra AMP.
    ''')
    code('''
    BOOT=Path('/kaggle/working/soccernet_finetune_bootstrap')
    subprocess.run([sys.executable,'-m','pip','install','--quiet','--target',str(BOOT),'uv==0.6.17'],check=True)
    sys.path.insert(0,str(BOOT))
    import uv
    UV=str(uv.find_uv_bin())
    ENV=Path('/kaggle/working/soccernet_eval_py311')
    PY=ENV/'bin/python'
    CHILD_ENV=os.environ.copy()
    CHILD_ENV.update({'PYTHONUNBUFFERED':'1','MPLBACKEND':'Agg','UV_LINK_MODE':'copy',
        'WANDB_DISABLED':'true','WANDB_MODE':'disabled','HF_HUB_DISABLE_TELEMETRY':'1',
        'TOKENIZERS_PARALLELISM':'false','USE_TF':'0','USE_FLAX':'0','NO_ALBUMENTATIONS_UPDATE':'1',
        'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','NUMBA_NUM_THREADS':'2',
        'CUBLAS_WORKSPACE_CONFIG':':4096:8','YOLO_CONFIG_DIR':str(ROOT/'runtime/coordinator')})
    CHILD_ENV.pop('CUDA_VISIBLE_DEVICES',None)
    if not PY.exists():subprocess.run([UV,'venv','--python','3.11','--seed',str(ENV)],env=CHILD_ENV,check=True)
    subprocess.run([UV,'pip','install','--python',str(PY),'torch==2.6.0','torchvision==0.21.0',
        '--index-url','https://download.pytorch.org/whl/cu124'],env=CHILD_ENV,check=True)
    subprocess.run([UV,'pip','install','--python',str(PY),'-r',str(ROOT/'code/requirements.txt')],env=CHILD_ENV,check=True)

    def worker_env(gpu,label):
        env=CHILD_ENV.copy()
        directory=ROOT/'runtime'/label;directory.mkdir(parents=True,exist_ok=True)
        env['YOLO_CONFIG_DIR']=str(directory)
        env['CUDA_VISIBLE_DEVICES']=gpu
        return env

    def run_stage(action,model=None,gpu='0',allow_failure=False):
        label=action+('_'+model if model else '')
        command=[str(PY),'-u',str(ROOT/'code/runner.py'),action,'--root',str(ROOT)]
        if model:command+=['--model',model]
        print('Running:',label,flush=True)
        with (ROOT/'logs'/f'{label}.log').open('a',encoding='utf-8') as handle:
            process=subprocess.Popen(command,env=worker_env(gpu,label),cwd=str(ROOT),stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1)
            try:
                for line in process.stdout:
                    print(line,end='',flush=True);handle.write(line);handle.flush()
                exit_code=process.wait()
            except BaseException:
                process.terminate();process.wait();raise
        if exit_code and not allow_failure:raise RuntimeError(f'{label} lỗi. Xem log phía trên; có thể chạy cell ZIP cuối để lấy kết quả một phần.')
        return exit_code

    run_stage('prepare',gpu='')
    run_stage('preflight',gpu='0,1')
    ''')
    md('''
    ## 2. Fine-tune song song trên hai GPU

    Mỗi worker dùng logical device=0 sau khi giới hạn GPU vật lý. Cùng batch/recipe, không dùng DDP.
    Mỗi 20 giây in tiến độ; epoch đầu có thể lâu hơn do khởi tạo. Sau epoch5 đã có metric train-val trong log.
    Best được chọn bằng validation, không dùng regression/V10 để chọn checkpoint.
    Một worker lỗi vẫn để worker kia hoàn thành; ZIP cuối ghi rõ trạng thái từng model.
    ''')
    code('''
    jobs={}
    started=time.monotonic()
    try:
        for name,gpu in [('yolo26s',0),('yolo26m',1)]:
            log=(ROOT/'logs'/f'train_{name}.log').open('a',encoding='utf-8')
            command=[str(PY),'-u',str(ROOT/'code/runner.py'),'train','--root',str(ROOT),'--model',name]
            process=subprocess.Popen(command,env=worker_env(str(gpu),name),cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT)
            jobs[name]={'process':process,'log':log,'gpu':gpu}
            print(f'{name} → physical GPU {gpu}',flush=True)
        last=-20
        while any(j['process'].poll() is None for j in jobs.values()):
            elapsed=time.monotonic()-started
            if elapsed-last>=20:
                for name,job in jobs.items():
                    p=ROOT/'models'/name/'progress.json'
                    progress=json.loads(p.read_text()) if p.exists() else {}
                    epoch=progress.get('epoch_completed',0)
                    code=job['process'].poll()
                    print(f'[{elapsed/60:.1f} min] {name} GPU{job["gpu"]}: epoch {epoch}/{EPOCHS}; '+('running' if code is None else f'exit {code}'),flush=True)
                    if 'metrics_train_val' in progress:print(progress['metrics_train_val'],flush=True)
                last=elapsed
            time.sleep(2)
    except BaseException:
        for job in jobs.values():
            if job['process'].poll() is None:job['process'].terminate()
        for job in jobs.values():job['process'].wait()
        print('Đã dừng worker; giữ full checkpoint đã ghi. Chạy cell ZIP cuối để lưu trước khi tắt session.')
        raise
    finally:
        for job in jobs.values():job['log'].close()
    parallel={'wall_seconds':time.monotonic()-started,'workers':{n:{'physical_gpu':j['gpu'],'exit_code':j['process'].returncode} for n,j in jobs.items()}}
    (ROOT/'evidence/parallel_training.json').write_text(json.dumps(parallel,indent=2),encoding='utf-8')
    READY=[]
    for name in ['yolo26s','yolo26m']:
        status=ROOT/'models'/name/'train_status.json'
        if status.exists() and json.loads(status.read_text()).get('state')=='complete':READY.append(name)
        else:
            log=ROOT/'logs'/f'train_{name}.log'
            print(name,'CHƯA HOÀN TẤT. Log cuối:',flush=True)
            print('\\n'.join(log.read_text(errors='replace').splitlines()[-25:]),flush=True)
    print('Model đã train xong:',READY)
    ''')
    md('''
    ## 3. Đánh giá, benchmark, video và IDF1

    Đợi cả hai worker dừng rồi chạy từng model trên GPU0 để số đo tốc độ không bị lượt train khác ảnh hưởng.
    SoccerNet và V10 được đánh giá FP32 batch1; video/benchmark FP16. Đây là các thời gian đo khác nhau.
    IDF1 là chẩn đoán bổ sung trên ba clip game8 đã dùng; không phải HOTA/leaderboard chính thức.
    ''')
    code('''
    for name in READY:
        code=run_stage('post',model=name,gpu='0',allow_failure=True)
        if code:print(name,'có bước postprocess lỗi; ZIP vẫn giữ các phần đã hoàn thành.')
    ''')
    md('''
    ## 4. Báo cáo và tải ZIP

    Có thể chạy riêng cell này khi worker đã dừng để lấy checkpoint/log của lượt bị ngắt.
    ZIP gồm best.pt, last.pt, full resume mới nhất, biểu đồ train/eval, báo cáo so trước/sau, IDF1, CSV/log/video.
    Snapshot mỗi 5 epoch vẫn nằm trong Output; ZIP bỏ các bản snapshot trùng lớn.
    Trình duyệt có thể chặn tải tự động: dùng link ZIP hoặc Output nếu cần.
    ''')
    code('''
    from IPython.display import display,FileLink,Markdown,Image,Javascript
    run_stage('export',gpu='')
    display(Markdown((ROOT/'report/REPORT.md').read_text(encoding='utf-8')))
    print('TRẠNG THÁI — kiểm tra complete ở cả train và post:')
    print((ROOT/'status.json').read_text())
    for image in sorted((ROOT/'report').glob('*.png')):display(Image(filename=str(image)))
    archive=ROOT.parent/(ROOT.name+'_results.zip')
    link=os.path.relpath(archive,Path.cwd()).replace(os.sep,'/')
    print(f'ZIP: {archive} ({archive.stat().st_size/1024**2:.1f} MiB)')
    display(FileLink(link))
    for video in sorted((ROOT/'models').glob('*/videos/*.mp4')):
        display(FileLink(os.path.relpath(video,Path.cwd()).replace(os.sep,'/')))
    display(Javascript("const a=document.createElement('a');a.href="+json.dumps(link)+";a.download="+json.dumps(archive.name)+";document.body.appendChild(a);a.click();a.remove();"))
    ''')
    for c in cells:
        if c['cell_type']=='code':ast.parse(c['source'])
    notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11.0'}},'nbformat':4,'nbformat_minor':4}
    OUTPUT.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
    print('Notebook:',OUTPUT,OUTPUT.stat().st_size,flush=True)

if __name__=='__main__':build()
