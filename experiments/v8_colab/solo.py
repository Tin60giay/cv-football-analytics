import os, sys, time, json, shutil, zipfile, hashlib
from pathlib import Path
import torch, yaml
from ultralytics import YOLO
from ultralytics.utils.torch_utils import strip_optimizer

app=Path(__file__).resolve().parent
cfg=json.loads((app/'config.json').read_text())
out=Path(cfg['out'])
work=app/'local'
run=work/'fit'
data=work/'main'
gpu=torch.cuda.get_device_name(0)
batch=int(sys.argv[1]) if len(sys.argv)>1 else (8 if torch.cuda.get_device_properties(0).total_memory>=37*1024**3 else 3)
qa=cfg.get('qa',False)
names=['player','goalkeeper','referee','ball']

def atomic_json(p,d):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf8')
    tmp.replace(p)

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def publish(src,dst):
    dst.parent.mkdir(exist_ok=True,parents=True)
    key=sha(src)
    if dst.is_file() and sha(dst)==key:return key
    tmp=dst.with_suffix(dst.suffix+'.part')
    shutil.copyfile(src,tmp)
    if sha(tmp)!=key:raise IOError(dst)
    tmp.replace(dst)
    return key

def latest():
    choices=[]
    for f in out.glob('slot*/state.json'):
        try:
            state=json.loads(f.read_text())
            if all(sha(f.parent/k)==h for k,h in state['files'].items()):
                choices.append((state['epoch'],f.parent,state))
        except (OSError,ValueError,KeyError):pass
    if not choices and list(out.glob('slot*/state.json')):
        raise IOError('Không còn slot hợp lệ. Kiểm tra đồng bộ Drive.')
    return max(choices,key=lambda x:x[0]) if choices else (0,None,{})

def prepare():
    work.mkdir(exist_ok=True,parents=True)
    stamp=work/'ready'
    if stamp.exists() and stamp.read_text()==cfg['sha']:return
    if shutil.disk_usage(work).free<8*1024**3:raise IOError('Cần 8 GiB trống trên Colab.')
    archive=work/'data.zip'
    if not archive.exists() or sha(archive)!=cfg['sha']:
        if publish(Path(cfg['input']),archive)!=cfg['sha']:raise ValueError('Sai file ZIP.')
    with zipfile.ZipFile(archive) as z:
        assert json.loads(z.read('manifest.json'))['names']==names
        for split,n in [('train',10050),('val',1000)]:
            imgs=sorted(k for k in z.namelist() if k.startswith('main/images/'+split+'/') and k.endswith('.jpg'))
            assert len(imgs)==n
            if qa:
                limit=12 if split=='train' else 4
                imgs=imgs[::n//limit][:limit]
            for k in imgs:
                z.extract(k,work)
                z.extract(k.replace('/images/','/labels/').replace('.jpg','.txt'),work)
            print(split,len(imgs),flush=True)
    (data/'data.yaml').write_text(yaml.safe_dump(dict(path=data.as_posix(),train='images/train',val='images/val',names=names)))
    stamp.write_text(cfg['sha'])

def decide(history,limit,patience,delta,player,ball):
    best=-1.
    last=0
    for r in history:
        if r['map']>=best+delta and r['map']>best:
            best=r['map'];last=r['epoch']
    r=history[-1]
    if player is not None and ball is not None and r['map']>=max(h['map'] for h in history) and r['player']>=player and r['ball']>=ball:
        return 'target'
    if r['epoch']-last>=patience:return 'plateau'
    if r['epoch']>=limit:return 'limit'
    return 'running'

def main():
    out.mkdir(exist_ok=True,parents=True)
    plan={k:cfg[k] for k in ['sha','epochs','patience','delta','player','ball']}
    plan['model']='yolo26m'
    plan['imgsz']=320 if qa else 1280
    file=out/'plan.json'
    if file.exists() and json.loads(file.read_text())!=plan:
        raise ValueError('Đổi RUN_NAME khi đổi kế hoạch train. Giữ nguyên để resume.')
    atomic_json(file,plan)
    epoch,slot,state=latest()
    hist=state.get('history',[])
    weights=run/'weights'
    weights.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    print('GPU',gpu,'batch',batch,'đã hoàn thành',epoch,flush=True)
    if state.get('reason','running') in ['running','budget']:
        prepare()
        if slot:
            for key in state['files']:
                publish(slot/key,(run if key=='results.csv' else weights)/key)
            model=YOLO(str(weights/'last.pt'))
        else:model=YOLO(cfg.get('initial','yolo26m.pt'))
        def save(t):
            e=t.epoch+1
            assert e==len(hist)+1
            box=t.validator.metrics.box
            ap={names[int(i)]:float(x) for i,x in zip(box.ap_class_index,box.ap50)}
            hist.append(dict(epoch=e,map=float(t.fitness),**{k:ap.get(k,0.) for k in names}))
            why=decide(hist,cfg['epochs'],cfg['patience'],cfg['delta'],cfg['player'],cfg['ball'])
            if why=='running' and t.stop:why='native'
            if why=='running' and cfg['minutes'] and time.monotonic()-start>=60*cfg['minutes']:why='budget'
            dest=out/f'slot{e%2}'
            files={p.name:publish(p,dest/p.name) for p in map(Path,[t.last,t.best,t.csv])}
            s=dict(epoch=e,reason=why,history=hist,files=files,batch=t.batch_size,gpu=gpu)
            atomic_json(dest/'state.json',s)
            publish(dest/'results.csv',out/'results.csv')
            atomic_json(out/'progress.json',s)
            print(f"[Drive OK] epoch {e}/{cfg['epochs']} | mAP50-95 {t.fitness:.2%} | player AP50 {hist[-1]['player']:.2%} | ball AP50 {hist[-1]['ball']:.2%} | {why}",flush=True)
            if why!='running':t.stop=True
        model.add_callback('on_model_save',save)
        opts=dict(device=0,batch=batch,imgsz=plan['imgsz'],workers=0 if qa else 2,cache=False,data=str(data/'data.yaml'))
        if slot:model.train(resume=True,**opts)
        else:model.train(**opts,project=str(work),name='fit',exist_ok=True,epochs=cfg['epochs'],
                patience=cfg['patience'],optimizer='AdamW',lr0=.0005,seed=42,amp=True,save=True,
                plots=False,verbose=False,mosaic=.5,close_mosaic=2,warmup_epochs=1)
        epoch,slot,state=latest()
    if not slot or state['reason']=='running':raise RuntimeError('Thiếu checkpoint cuối.')
    strip_optimizer(str(slot/'best.pt'),str(work/'export.pt'))
    publish(work/'export.pt',out/'best.pt')
    publish(slot/'results.csv',out/'results.csv')
    atomic_json(out/'progress.json',state)
    print('Kết thúc',state['reason'],'| best.pt',out,flush=True)

if __name__=='__main__':
    try:main()
    except torch.cuda.OutOfMemoryError:sys.exit(42)
