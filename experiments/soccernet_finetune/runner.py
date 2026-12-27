"""Two independent SoccerNet fine-tunes; fixed game splits and before/after eval."""
from __future__ import annotations
import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
import evaluation_support as support
from render_helpers import clean_json, save, read, sha, check_names, gpu_info

MODELS = ['yolo26s', 'yolo26m']
NAMES = ['ball', 'goalkeeper', 'player', 'referee']


def prepare(root, cfg):
    import yaml
    support.COUNTS = {'train':5025,'val':1000,'test':570}
    prepared = root / 'prepared'
    (prepared / 'code').mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / 'code/asset_index.json', prepared / 'code/asset_index.json')
    support.prepare_mounted(prepared, cfg)
    active = read(prepared / 'active_models.json')
    if active != MODELS:
        raise RuntimeError('Expected exactly YOLO26s and YOLO26m inputs')
    index = read(root / 'code/asset_index.json')
    spec = index['split_spec']
    a,b,c = [set(spec[k]) for k in ['train_games','val_games','regression_games']]
    if a & b or a & c or b & c:
        raise ValueError('Game split overlap')
    for name in MODELS:
        dst = root / 'initial' / name / 'best.pt'
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(prepared / 'models' / name / 'weights/best.pt', dst)
    assets = root / 'assets'
    assets.mkdir(exist_ok=True)
    for name in cfg['videos']:
        dst = assets / name
        if not dst.exists():
            try:
                dst.symlink_to(prepared / 'assets' / name, target_is_directory=True)
            except OSError:
                shutil.copytree(prepared / 'assets' / name,dst)
    data = {'path':str(prepared / 'dataset'),'train':'images/train','val':'images/val','test':'images/test','nc':4,'names':NAMES}
    (root / 'data_soccernet.yaml').write_text(yaml.safe_dump(data,sort_keys=False),encoding='utf-8')
    if cfg['evaluate_v10']:
        manifests = list(Path(cfg['input_root']).rglob('v10_eval_manifest.json'))
        bundle = manifests[0].parent if len(manifests)==1 else None
        archive = None
        handles=[]
        try:
            if bundle is None:
                for path in Path(cfg['input_root']).rglob('*.zip'):
                    z=zipfile.ZipFile(path);handles.append(z)
                    if 'v10_eval_manifest.json' in z.namelist():
                        if archive is not None:
                            raise ValueError('Multiple V10 evaluation bundles')
                        archive=z
            if bundle is None and archive is None:
                raise FileNotFoundError('Thêm v10_eval_62_images.zip vào Kaggle Input để test lại V10. Nếu chỉ chạy SoccerNet, đặt EVALUATE_V10=False trước khi bắt đầu RUN_NAME mới.')
            manifest=read(bundle/'v10_eval_manifest.json') if bundle else json.loads(archive.read('v10_eval_manifest.json'))
            if manifest['dataset_fingerprint'] != '178dacd89d178f372acdcc28893b708df3d37fbb309a75d408893dd1435f2cdf':
                raise ValueError('Wrong V10 dataset version')
            destination=prepared/'v10'
            for row in manifest['files']:
                target=(destination/row['path']).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError('Unsafe V10 path')
                data_bytes=(bundle/row['path']).read_bytes() if bundle else archive.read(row['path'])
                if len(data_bytes)!=row['bytes'] or support.hashlib.sha256(data_bytes).hexdigest()!=row['sha256']:
                    raise ValueError('V10 file hash mismatch: '+row['path'])
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data_bytes)
            for split,count in [('val',43),('test',19)]:
                if len(list((destination/'images'/split).glob('*.jpg')))!=count:
                    raise ValueError('Wrong V10 heldout count')
            (root/'data_v10.yaml').write_text(yaml.safe_dump({'path':str(destination),'train':None,'val':'images/val','test':'images/test','nc':4,'names':NAMES},sort_keys=False),encoding='utf-8')
            save(root/'evidence/v10_manifest.json',manifest)
        finally:
            for z in handles:z.close()
    shutil.copy2(prepared/'evidence/input_manifest.json',root/'evidence/input_manifest.json')
    shutil.copy2(prepared/'evidence/input_verification.json',root/'evidence/input_verification.json')
    print('[prepare] Train5025 / val1000 / regression570; class remap verified; game split disjoint. V10 reevaluation:',cfg['evaluate_v10'],flush=True)


def preflight(root,cfg):
    import torch
    import supervision
    import sentencepiece
    import google.protobuf
    from ultralytics import YOLO
    from render_helpers import open_capture
    if not torch.cuda.is_available() or torch.cuda.device_count()<2:
        raise RuntimeError('Chọn Settings GPU T4 x2. Hai model cần hai GPU riêng.')
    if shutil.disk_usage(root).free < 3*1024**3:
        raise RuntimeError('Cần ít nhất 3 GiB trống sau chuẩn bị dữ liệu để lưu checkpoint/video.')
    cache=root/'assets/weights'
    cache.mkdir(parents=True,exist_ok=True)
    model=YOLO(str(cache/'yolo26n.pt'))  # one-time AMP-check asset, not training initialization
    del model
    for i,name in enumerate(MODELS):
        model=YOLO(str(root/'initial'/name/'best.pt'))
        check_names(model.names)
        cap=open_capture(root/'assets'/cfg['videos'][0]);ok,frame=cap.read();cap.release()
        if not ok:raise RuntimeError('Demo source unreadable')
        model.predict(frame,imgsz=cfg['imgsz'],device=i,quantize=32,nms=True,verbose=False)
        del model;gc.collect();torch.cuda.empty_cache()
    if cfg['make_videos']:
        if not shutil.which('ffmpeg'):raise RuntimeError('ffmpeg missing')
        from transformers import AutoProcessor,SiglipVisionModel
        from team_classifier import SIGLIP_MODEL_PATH,SIGLIP_REVISION
        AutoProcessor.from_pretrained(SIGLIP_MODEL_PATH,revision=SIGLIP_REVISION)
        feature=SiglipVisionModel.from_pretrained(SIGLIP_MODEL_PATH,revision=SIGLIP_REVISION)
        del feature
    save(root/'evidence/runtime.json',{'torch':torch.__version__,'gpus':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
         'supervision':supervision.__version__,'sentencepiece':sentencepiece.__version__,'protobuf':google.protobuf.__version__})
    (root/'evidence/pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    print('[preflight] Both GPUs, initial weights, AMP cache and video dependencies ready.',flush=True)


def train(root,cfg,name):
    import torch
    from ultralytics import YOLO,settings
    os.chdir(root/'assets')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Worker must see exactly one physical GPU via CUDA_VISIBLE_DEVICES')
    # Match the public settings path before AMP checks import/use their cached weights.
    amp_dir=Path(settings['weights_dir'])
    if not amp_dir.is_absolute():amp_dir=(root/'assets'/amp_dir).resolve()
    amp_dir.mkdir(parents=True,exist_ok=True)
    source_amp=root/'assets/weights/yolo26n.pt'
    if (amp_dir/'yolo26n.pt').resolve()!=source_amp.resolve():
        shutil.copy2(source_amp,amp_dir/'yolo26n.pt')
    out=root/'models'/name
    out.mkdir(parents=True,exist_ok=True)
    status=out/'train_status.json'
    published=out/'weights'
    published.mkdir(exist_ok=True)
    if status.exists() and read(status).get('state')=='complete':
        if read(status)['best_sha256']!=sha(published/'best.pt'):
            raise ValueError('Completed checkpoint hash changed')
        print(f'[{name}] completed run reused',flush=True);return
    source=root/'initial'/name/'best.pt'
    resume=False
    finished_checkpoint=False
    run=out/'train'
    if run.exists() and any(run.iterdir()):
        if not cfg['resume_interrupted']:raise RuntimeError('Partial run exists; enable RESUME_INTERRUPTED or use a new RUN_NAME')
        source=published/'resume_checkpoint.pt'
        if not source.exists():source=run/'weights/last.pt'
        if not source.exists():raise RuntimeError('No full checkpoint available in partial run; use new RUN_NAME')
        ckpt=torch.load(source,map_location='cpu',weights_only=False)
        if ckpt.get('optimizer') is None or not 0<=ckpt.get('epoch',-1)<cfg['epochs']:
            raise RuntimeError('Checkpoint cannot resume the unfinished epoch plan')
        finished_checkpoint=ckpt['epoch']==cfg['epochs']-1
        del ckpt
        resume=not finished_checkpoint
    model=YOLO(str(source));check_names(model.names)
    started=time.time()
    save(status,{'state':'running','resume':resume,'initial_sha256':sha(root/'initial'/name/'best.pt'),'runtime':gpu_info()})
    def saved(trainer):
        # This callback runs before final_eval strips optimizer from best/last.
        temp=published/'resume_checkpoint.pt.tmp'
        shutil.copy2(trainer.last,temp);temp.replace(published/'resume_checkpoint.pt')
        epoch=trainer.epoch+1
        if epoch%cfg['save_every']==0:
            target=out/'checkpoints'/f'epoch{epoch:03d}.pt'
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(trainer.last,target)
    def progress(trainer):
        if trainer.epoch>=trainer.epochs:return
        epoch=trainer.epoch+1
        save(out/'progress.json',{'epoch_completed':epoch,'epochs':trainer.epochs,'metrics_train_val':clean_json(trainer.metrics),
             'seconds':time.time()-started,'eta_seconds_rough':(time.time()-started)/max(1,epoch-trainer.start_epoch)*(trainer.epochs-epoch)})
        print(f'[{name}] epoch {epoch}/{trainer.epochs}; train-val {trainer.metrics}',flush=True)
    model.add_callback('on_model_save',saved)
    model.add_callback('on_fit_epoch_end',progress)
    args=dict(data=str(root/'data_soccernet.yaml'),epochs=cfg['epochs'],imgsz=cfg['imgsz'],batch=cfg['batch'],
        device=0,workers=cfg['workers'],seed=cfg['seed'],deterministic=True,optimizer='AdamW',lr0=cfg['lr0'],lrf=.1,
        momentum=.9,weight_decay=.0005,nbs=64,warmup_epochs=1,amp=True,cache=False,patience=cfg['epochs'],
        close_mosaic=min(5,cfg['epochs']),mosaic=.5,mixup=0.0,copy_paste=0.0,nms=True,
        project=str(out),name='train',exist_ok=True,save=True,save_period=-1,plots=True,verbose=False)
    save(out/'train_protocol.json',{'initial_sha256':sha(root/'initial'/name/'best.pt'),'args':args,'resume':resume,
        'note':'New fine-tune from V10 best.pt; optimizer reset on first invocation. Independent one-GPU worker, equal batch/seed/recipe.'})
    if finished_checkpoint:print(f'[{name}] final epoch already saved; recover published checkpoints without training again.',flush=True)
    elif resume:model.train(resume=True,device=0,workers=cfg['workers'],data=str(root/'data_soccernet.yaml'))
    else:model.train(**args)
    for filename in ['best.pt','last.pt']:
        src=run/'weights'/filename
        if not src.exists():raise RuntimeError('Missing checkpoint after train: '+str(src))
        shutil.copy2(src,published/filename)
    if finished_checkpoint:
        from ultralytics.utils.torch_utils import strip_optimizer
        for filename in ['best.pt','last.pt']:strip_optimizer(published/filename)
    full=torch.load(published/'resume_checkpoint.pt',map_location='cpu',weights_only=False)
    if full.get('optimizer') is None:raise RuntimeError('Full optimizer checkpoint not preserved')
    ckpt_info={'stored_epoch_zero_based':full['epoch'],'planned_epochs':full['train_args']['epochs'],'has_optimizer':True}
    del full
    save(status,{'state':'complete','seconds_this_invocation':time.time()-started,'best_sha256':sha(published/'best.pt'),
         'last_sha256':sha(published/'last.pt'),'resume_sha256':sha(published/'resume_checkpoint.pt'),
         'resume_checkpoint':ckpt_info,'runtime':gpu_info()})


def evaluate(root,cfg,name,dataset):
    import torch
    import numpy as np
    from ultralytics import YOLO
    out=root/'models'/name
    best=out/'weights/best.pt'
    for split in ['val','test']:
        target=out/f'{dataset}_{split}_metrics.json'
        if target.exists() and read(target)['best_sha256']==sha(best) and read(target)['config']==cfg:
            print(f'[{name}] reuse {dataset}/{split}',flush=True);continue
        model=YOLO(str(best));check_names(model.names)
        print(f'[{name}] evaluate {dataset}/{split}, FP32 batch1',flush=True)
        started=time.time()
        metrics=model.val(data=str(root/f'data_{dataset}.yaml'),split=split,imgsz=cfg['imgsz'],batch=1,
            device=0,workers=cfg['workers'],quantize=32,nms=True,conf=.001,iou=.7,max_det=300,rect=True,augment=False,
            plots=True,save_txt=True,save_conf=True,save_json=False,project=str(out/'eval'/dataset),name=split,exist_ok=True,verbose=False)
        classes={}
        for i,cls in enumerate(metrics.box.ap_class_index):
            classes[NAMES[int(cls)]]={'precision':float(metrics.box.p[i]),'recall':float(metrics.box.r[i]),
                'ap50':float(metrics.box.ap50[i]),'ap50_95':float(metrics.box.ap[i])}
        save(target,{'model':name,'dataset':dataset,'split':split,'head':'nms','best_sha256':sha(best),'config':cfg,
            'all':{'precision':float(metrics.box.mp),'recall':float(metrics.box.mr),'ap50':float(metrics.box.map50),'ap50_95':float(metrics.box.map)},
            'classes':classes,'speed_ms':metrics.speed,'seconds':time.time()-started,'runtime':gpu_info(),
            'confusion_matrix':np.asarray(metrics.confusion_matrix.matrix).tolist(),
            'note':'SoccerNet test means previously used regression game8. P/R at evaluator-selected point, not video threshold.'})
        del model,metrics;gc.collect();torch.cuda.empty_cache()


def postprocess(root,cfg,name):
    state=read(root/'models'/name/'train_status.json')
    if state.get('state')!='complete':raise RuntimeError('Train incomplete: '+name)
    stages={}
    actions=[('soccernet',lambda:evaluate(root,cfg,name,'soccernet'))]
    if cfg['evaluate_v10']:actions.append(('v10',lambda:evaluate(root,cfg,name,'v10')))
    actions.append(('benchmark',lambda:support.benchmark(root,cfg,name)))
    if cfg['make_videos']:
        from render_helpers import video
        actions.append(('videos',lambda:video(root,cfg,name)))
        from tracking_metrics import compute
        actions.append(('tracking_diagnostic',lambda:compute(root,cfg,name)))
    for label,fn in actions:
        try:fn();stages[label]='complete'
        except Exception:
            error=traceback.format_exc();print(error,flush=True)
            stages[label]={'state':'failed','error':error}
        save(root/'models'/name/'post_status.json',stages)
    if any(v!='complete' for v in stages.values()):raise RuntimeError('Postprocess partly failed; see post_status.json')


def report(root,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    out=root/'report';out.mkdir(exist_ok=True)
    baseline=read(root/'code/baselines.json')
    rows=[];status={}
    for name in MODELS:
        folder=root/'models'/name
        status[name]={}
        for phase in ['train','post']:
            p=folder/f'{phase}_status.json'
            status[name][phase]=read(p) if p.exists() else {'state':'not_started'}
        for dataset in ['soccernet','v10']:
            for split in ['val','test']:
                before=baseline[name][dataset][split]
                after_path=folder/f'{dataset}_{split}_metrics.json'
                entries=[('before',before)]
                if after_path.exists():entries.append(('after',read(after_path)))
                for stage,entry in entries:
                    for cls,metrics in {'all':entry['all'],**entry['classes']}.items():
                        rows.append({'model':name,'dataset':dataset,'split':split,'stage':stage,'class':cls,
                            **{k:metrics[k] for k in ['precision','recall','ap50','ap50_95']},'best_sha256':entry['best_sha256']})
    with (out/'before_after_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save(root/'status.json',status)
    save(out/'summary.json',{'training_and_post_status':status,'metrics':rows,'config':cfg})
    for dataset in ['soccernet','v10']:
        fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
        for ax,split in zip(axes,['val','test']):
            categories=['all']+NAMES
            for i,(name,stage) in enumerate([(m,s) for m in MODELS for s in ['before','after']]):
                values=[]
                for cls in categories:
                    match=[r for r in rows if (r['model'],r['dataset'],r['split'],r['stage'],r['class'])==(name,dataset,split,stage,cls)]
                    values.append(match[0]['ap50_95']*100 if match else np.nan)
                ax.bar(np.arange(5)+(i-1.5)*.2,values,.19,label=f'{name} {stage}')
            ax.set_xticks(np.arange(5),categories,rotation=20);ax.set_ylim(0,100)
            ax.set_title(f'{dataset}: '+('regression game8' if dataset=='soccernet' and split=='test' else split))
            ax.set_ylabel('AP50-95 (%)');ax.legend(fontsize=8)
        fig.tight_layout();fig.savefig(out/f'{dataset}_before_after.png',dpi=150);plt.close(fig)
    lines=['# SoccerNet fine-tune: before / after','',
        'Initial V10 weights -> NEW AdamW optimizer -> 5025 SoccerNet train images -> best selected by game9 validation.',
        'Validation 1000 frames/game9. Regression 570 frames/game8 (previously used, not untouched final test).',
        'V10 before: 43 val, 19 test. SoccerNet before scores are from the verified previous ZIP with the same initial checkpoint hashes.',
        'After: same pinned runtime, NMS, image size, FP32 batch1. P/R are evaluator-selected, not fixed video-threshold rates.',
        'Video IDs are within-clip track IDs, not jersey numbers. Ball circles are actual detections.',
        'Before/after plots explicitly leave missing after results blank if any stage failed.', '',
        '| Model | Dataset | Split | Stage | All AP50-95 | Player AP50-95 | Ball AP50-95 |',
        '|---|---|---|---|---:|---:|---:|']
    for name in MODELS:
        for dataset in ['soccernet','v10']:
            for split in ['val','test']:
                for stage in ['before','after']:
                    group=[r for r in rows if (r['model'],r['dataset'],r['split'],r['stage'])==(name,dataset,split,stage)]
                    if group:
                        values={r['class']:r['ap50_95']*100 for r in group}
                        lines.append(f'| {name} | {dataset} | {split} | {stage} | {values["all"]:.2f} | {values["player"]:.2f} | {values["ball"]:.2f} |')
    lines+=['','Check status.json and logs before treating a partial ZIP as a completed experiment.',
       'Full resume_checkpoint.pt includes optimizer/epoch, saved before final stripping. Resume is for interruption within the planned epoch count; completing 20 epochs does not authorize or automatically schedule a longer run.',
       'Periodic checkpoints every 5 epochs remain in Kaggle Output; ZIP includes best.pt, last.pt and the latest full resume checkpoint per model to avoid duplicate large snapshots.']
    for name in MODELS:
        p=root/f'models/{name}/videos/tracking_diagnostic.json'
        if p.exists():
            m=read(p)
            before=baseline[name]['tracking_diagnostic']
            lines+=['',f'{name} IDF1 before {before["idf1"]*100:.2f}% -> after {m["metrics"]["idf1"]*100:.2f}%; switches {before["num_switches"]:.0f} -> {m["metrics"]["num_switches"]:.0f}.',
                    'Supplementary all-human known-regression diagnostic; same IoU .5 and thresholds, not official HOTA. Clip duration must remain 30s to compare with the 30s baseline.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def package(root,cfg):
    report(root,cfg)
    paths=[root/'config.json',root/'status.json',root/'data_soccernet.yaml',root/'data_v10.yaml']
    for folder in ['models','report','logs','evidence','code']:
        for p in (root/folder).rglob('*'):
            if not p.is_file() or '__pycache__' in p.parts or p.name.endswith(('.tmp','.cache')) or '_temporary' in p.name:continue
            if p.suffix=='.pt' and p.parent!=root/'models'/p.relative_to(root/'models').parts[0]/'weights':continue
            paths.append(p)
    paths=sorted(set(p for p in paths if p.is_file()))
    inventory=[{'path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in paths]
    save(root/'output_manifest.json',inventory)
    final=root.parent/f'{root.name}_results.zip';temp=final.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for p in paths+[root/'output_manifest.json']:z.write(p,p.relative_to(root).as_posix())
    temp.replace(final);print('RESULT ZIP:',final,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','preflight','train','post','export'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--model',choices=MODELS)
    args=parser.parse_args();root=args.root.resolve();cfg=read(root/'config.json')
    if args.action=='prepare':prepare(root,cfg)
    elif args.action=='preflight':preflight(root,cfg)
    elif args.action=='train':
        try:train(root,cfg,args.model)
        except Exception:
            save(root/f'models/{args.model}/train_status.json',{'state':'failed','error':traceback.format_exc()})
            raise
    elif args.action=='post':postprocess(root,cfg,args.model)
    else:package(root,cfg)

if __name__=='__main__':main()
