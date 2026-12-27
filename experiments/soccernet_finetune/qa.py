"""Real-data preparation + real-checkpoint short training integration tests."""
from pathlib import Path
import ast
import base64
import copy
import hashlib
import json
import os
import shutil
import sys
import zipfile
import zlib
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
PREV=HERE.parent/'soccernet_checkpoint_eval'
QA=HERE/'qa_run';QA.mkdir(exist_ok=True)
runtime=QA/'runtime';runtime.mkdir(exist_ok=True)
os.environ.update({'YOLO_CONFIG_DIR':str(runtime),'CUDA_VISIBLE_DEVICES':'0','USE_TF':'0','USE_FLAX':'0','MPLBACKEND':'Agg',
 'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','NUMBA_NUM_THREADS':'2',
 'TOKENIZERS_PARALLELISM':'false','NO_ALBUMENTATIONS_UPDATE':'1','WANDB_DISABLED':'true','WANDB_MODE':'disabled'})
sys.path[:0]=[str(HERE),str(HERE.parent/'yolo26_round1/qa_official'),str(HERE.parent/'yolo26_round1/qa_deps')]
sys.stdout.reconfigure(encoding='utf-8')
import runner


def verify():
    import nbformat
    nb=nbformat.read(PROJECT/'notebooks/14_soccernet_finetune_yolo26s_m_20epochs.ipynb',as_version=4)
    nbformat.validate(nb)
    cfg=None;payload=None
    for cell in nb.cells:
        if cell.cell_type!='code':continue
        tree=ast.parse(cell.source)
        for stmt in tree.body:
            if not isinstance(stmt,ast.Assign):continue
            names=[t.id for t in stmt.targets if isinstance(t,ast.Name)]
            if 'PAYLOAD' in names:payload=ast.literal_eval(stmt.value)
            if 'CONFIG' in names:
                namespace={'RUN_NAME':'soccernet_finetune20_seed42','EPOCHS':20,'BATCH_PER_MODEL':6,'RESUME_INTERRUPTED':True,'MAKE_VIDEOS':True,'EVALUATE_V10':True}
                exec(compile(ast.Module(body=[stmt],type_ignores=[]),'<cfg>','exec'),namespace);cfg=namespace['CONFIG']
    for name,encoded in payload.items():assert zlib.decompress(base64.b64decode(encoded))==(HERE/name).read_bytes(),name
    idx=runner.read(HERE/'asset_index.json')
    rows=[r for r in idx['files'] if r['path'].startswith('dataset/labels/train/')]
    assert len(rows)==5025
    remap={0:2,1:1,2:3,3:0}
    for row in rows:
        original=PROJECT/'datasets/soccernet_/c8855698dee5'/Path(row['path']).relative_to('dataset')
        old=original.read_text().splitlines();new=base64.b64decode(row['embedded']).decode().splitlines()
        assert len(old)==len(new)
        for a,b in zip(old,new):
            a,b=a.split(),b.split();assert remap[int(a[0])]==int(b[0]) and a[1:]==b[1:]
    print('[QA] Notebook, all embedded sources, 5025 train remaps OK',flush=True)
    return cfg


def preparation(cfg):
    source=PREV/'qa_run/input'
    target=source/'v10_eval_62_images.zip'
    if not target.exists():os.link(HERE/'v10_eval_62_images.zip',target)
    cfg=copy.deepcopy(cfg);cfg['input_root']=str(source)
    cfg['model_paths']={name:str(source/name) for name in runner.MODELS}
    root=QA/'full_prepare'
    for folder in ['code','models','evidence','logs','report']:(root/folder).mkdir(parents=True,exist_ok=True)
    shutil.copy2(HERE/'asset_index.json',root/'code/asset_index.json')
    runner.prepare(root,cfg)
    assert len(list((root/'prepared/dataset/images/train').glob('*.jpg')))==5025
    assert len(list((root/'prepared/v10/images/val').glob('*.jpg')))==43
    assert len(list((root/'prepared/v10/images/test').glob('*.jpg')))==19
    print('[QA] Full raw SoccerNet preparation + exact V10 heldout124 file hashes passed',flush=True)
    return root,cfg


def smoke(prepared,cfg):
    import torch
    import yaml
    root=QA/'smoke'
    for folder in ['code','models','evidence','logs','report','assets/weights','initial']:(root/folder).mkdir(parents=True,exist_ok=True)
    for name in ['asset_index.json','baselines.json']:shutil.copy2(HERE/name,root/'code'/name)
    shutil.copy2(HERE.parent/'yolo26_round1/qa_run/assets/yolo26n.pt',root/'assets/weights/yolo26n.pt')
    for name in runner.MODELS:
        (root/'initial'/name).mkdir(exist_ok=True)
        shutil.copy2(prepared/'initial'/name/'best.pt',root/'initial'/name/'best.pt')
    for dataset,source in [('soccernet',prepared/'prepared/dataset'),('v10',prepared/'prepared/v10')]:
        for split,count in [('train',8),('val',2),('test',2)]:
            if dataset=='v10' and split=='train':continue
            for kind,ext in [('images','jpg'),('labels','txt')]:
                folder=root/dataset/kind/split;folder.mkdir(parents=True,exist_ok=True)
                for p in sorted((source/kind/split).glob('*.'+ext))[:count]:shutil.copy2(p,folder/p.name)
        data={'path':str(root/dataset),'train':'images/train' if dataset=='soccernet' else None,'val':'images/val','test':'images/test','nc':4,'names':runner.NAMES}
        (root/f'data_{dataset}.yaml').write_text(yaml.safe_dump(data),encoding='utf-8')
    seq='SNMOT-136'
    if not (root/'assets'/seq).exists():shutil.copytree(prepared/'assets'/seq,root/'assets'/seq)
    cfg=copy.deepcopy(cfg)
    cfg.update({'epochs':1,'imgsz':640,'batch':2,'workers':0,'videos':[seq],'video_seconds':.2,
                'benchmark_frames':10,'warmup_frames':1,'calibration_sample_frames':2,'calibration_max_crops':16})
    runner.save(root/'config.json',cfg)
    ffmpeg=PROJECT/'kaggle/qa/py314_numpy2_venv/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe'
    bindir=QA/'bin';bindir.mkdir(exist_ok=True);shutil.copy2(ffmpeg,bindir/'ffmpeg.exe')
    os.environ['PATH']=str(bindir)+os.pathsep+os.environ['PATH']
    for name in runner.MODELS:
        runner.train(root,cfg,name)
        s=runner.read(root/f'models/{name}/train_status.json')
        assert s['state']=='complete' and s['resume_checkpoint']['has_optimizer']
        assert s['resume_checkpoint']['stored_epoch_zero_based']==0
        assert runner.sha(root/f'models/{name}/weights/best.pt')!=runner.sha(root/f'initial/{name}/best.pt')
        runner.postprocess(root,cfg,name)
    runner.package(root,cfg)
    path=root.parent/(root.name+'_results.zip')
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        assert len([n for n in z.namelist() if n.endswith('.pt')])==6
        assert not any(n.startswith(('prepared/','initial/','assets/')) for n in z.namelist())
        for name in runner.MODELS:
            assert f'models/{name}/videos/tracking_diagnostic.json' in z.namelist()
    runner.save(QA/'verification.json',{'state':'passed','scope':'Notebook embedded files; all 5025 training label remaps; full5025/1000/570 plus2250demo frame preparation and exactV10 hashes. Real S/M V10 initial weights each fine-tuned one epoch on8real images at640 batch2, full optimizer resume callback preserved; eight 2-image standalone eval passes; two benchmarks, two5-frame H264 videos, MOT diagnostic and ZIP CRC/hash scope.',
        'not_claimed':'No full20epoch training, no 2T4 parallel hardware test, no representative accuracy from smoke.'})
    print('[QA] PASS real checkpoint train -> full resume -> both datasets eval -> videos/IDF1 -> ZIP',flush=True)


if __name__=='__main__':
    cfg=verify();root,cfg=preparation(cfg)
    if '--prepare-only' not in sys.argv:smoke(root,cfg)
