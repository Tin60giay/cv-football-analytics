from pathlib import Path
import os, json, shutil, hashlib, sys, zipfile, gc
import torch, yaml
from ultralytics import YOLO
from cvfootball.ball_specialist import build_p2_config
from cvfootball.data import NAMES, atomic_json

HERE=Path(__file__).resolve().parent
C=json.loads((HERE/'config.json').read_text())
WORK=HERE/'work'
DATA=WORK/'data'
OUT=Path(C['output'])
SMALL=C['quick']
SIZE=320 if SMALL else 1280
GPU=torch.cuda.get_device_name(0)
BIG=torch.cuda.get_device_properties(0).total_memory>=37*1024**3
BATCH={'M':8,'L':6,'P2':6} if BIG else {'M':3,'L':2,'P2':2}
STAGES=['M','P2','L']

def sha(p):
    with open(p,'rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
        return h.hexdigest()

def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_suffix(dst.suffix+'.part')
    shutil.copyfile(src,tmp)
    digest=sha(src)
    if sha(tmp)!=digest: raise IOError(f'Copy verification failed: {dst}')
    os.replace(tmp,dst)
    return digest

def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True)
    plan={k:C[k] for k in ['epochs','quick','sha','revision']}
    plan['size']=SIZE
    cfg=OUT/'plan.json'
    if cfg.exists() and json.loads(cfg.read_text())!=plan:
        raise ValueError('Cấu hình khác lần trước. Đặt RUN_NAME mới hoặc khôi phục cấu hình cũ.')
    atomic_json(cfg,plan)
    stamp=DATA/'.ready'
    if not stamp.exists() or stamp.read_text()!=C['sha']:
        if shutil.disk_usage(WORK).free<12*1024**3:raise RuntimeError('Cần 12 GiB trống trên máy Colab')
        z=WORK/'source.zip'
        if not z.exists() or sha(z)!=C['sha']:
            if copy(Path(C['input']),z)!=C['sha']: raise ValueError('Sai SHA256 của soccer_v8.zip')
        with zipfile.ZipFile(z) as archive:
            for entry in archive.infolist():
                file=DATA/entry.filename
                if not file.exists() or file.stat().st_size!=entry.file_size:archive.extract(entry,DATA)
        meta=json.loads((DATA/'manifest.json').read_text())
        assert meta['names']==NAMES and meta['counts']['train']==10050
        for split in ['train','val','test']:
            folder=DATA/'ball/images'/split
            folder.mkdir(exist_ok=True,parents=True)
            for f in (DATA/'main/images'/split).glob('*.jpg'):
                dest=folder/f.name
                if not dest.exists():
                    try:os.link(f,dest)
                    except OSError:shutil.copyfile(f,dest)
        stamp.write_text(C['sha'])
    for tag in ['main','ball']:
        d=DATA/tag
        obj={'path':d.as_posix(),'names':NAMES if tag=='main' else ['ball']}
        for split in ['train','val','test']:
            obj[split]=f'images/{split}'
            if SMALL:
                files=sorted((d/obj[split]).glob('*.jpg'))
                sel=files[::max(1,len(files)//(12 if split=='train' else 4))][:12 if split=='train' else 4]
                if tag=='ball' and split=='train':sel[-1]=next((d/obj[split]).glob('*crop.jpg'))
                listing=d/(split+'.txt')
                listing.write_text('\n'.join(p.as_posix() for p in sel))
                obj[split]=listing.name
        (d/'data.yaml').write_text(yaml.safe_dump(obj))
    print(GPU,BATCH,SIZE,json.loads((DATA/'manifest.json').read_text())['counts'],flush=True)

def valid(folder,record):
    return all((folder/k).is_file() and sha(folder/k)==v for k,v in record['files'].items())

def latest(folder):
    states=[]
    for p in folder.glob('slot*/state.json'):
        try:
            s=json.loads(p.read_text())
            if valid(p.parent,s):states.append((s['epoch'],p.parent,s))
        except (OSError,ValueError):pass
    if not states and list(folder.glob('slot*/state.json')):
        raise RuntimeError('Không còn checkpoint hợp lệ. Kiểm tra Drive trước khi chạy tiếp.')
    return max(states,key=lambda t:t[0]) if states else (0,None,{})

def train(tag,batch):
    from ultralytics.utils.torch_utils import strip_optimizer
    folder=OUT/tag
    folder.mkdir(exist_ok=True,parents=True)
    done=folder/'done.json'
    if done.is_file() and valid(folder,json.loads(done.read_text())):
        print(tag,'completed, skipping');return
    n,slot,state=latest(folder)
    run=WORK/'runs'/tag
    weights=run/'weights'
    weights.mkdir(exist_ok=True,parents=True)
    if slot:
        for key in ['last.pt','best.pt','results.csv']:
            copy(slot/key,(run if key.endswith('csv') else weights)/key)
        print('Resume',tag,'after epoch',n,'GPU',GPU,'batch',batch,flush=True)
    epochs=C['epochs'][tag]
    if n<epochs and not state.get('stopped'):
        if slot: model=YOLO(str(weights/'last.pt'))
        elif tag=='P2':
            model=YOLO(str(build_p2_config(WORK))).load(str(DATA/'detector_best34.pt'))
        else:
            model=YOLO(C.get('init',{}).get(tag,'yolo26'+tag.lower()+'.pt'))
        def save(t):
            epoch=t.epoch+1
            dest=folder/f'slot{epoch%2}'
            files={}
            for file in [Path(t.last),Path(t.best),Path(t.csv)]:
                if file.name=='best.pt' and (dest/file.name).exists() and sha(file)==sha(dest/file.name):
                    files[file.name]=sha(file)
                else:files[file.name]=copy(file,dest/file.name)
            atomic_json(dest/'state.json',dict(epoch=epoch,files=files,stopped=bool(t.stop),gpu=GPU,batch=t.batch_size))
            print(f'[Drive] {tag} {epoch}/{epochs} OK',flush=True)
            if os.getenv('V8_QA_BREAK')=='1' and epoch==1:raise InterruptedError('QA restart')
        model.add_callback('on_model_save',save)
        opts=dict(device=0,workers=0 if SMALL else 2,batch=batch,imgsz=SIZE,cache=False,
                  data=str(DATA/('ball' if tag=='P2' else 'main')/'data.yaml'))
        if slot:model.train(resume=True,**opts)
        else:model.train(**opts,project=str(WORK/'runs'),name=tag,exist_ok=True,
                         epochs=epochs,optimizer='AdamW',lr0=.0005,seed=42,
                         patience=8,close_mosaic=min(5,epochs//3),mosaic=.5,warmup_epochs=1,
                         amp=True,save=True,plots=False,verbose=False)
        n,slot,state=latest(folder)
        if not slot or (n<epochs and not state.get('stopped')):raise RuntimeError('Missing final checkpoint')
    # Resume slots stay untouched even if Ultralytics strips its working copies.
    strip_optimizer(str(slot/'best.pt'),str(run/'deploy.pt'))
    files={'best.pt':copy(run/'deploy.pt',folder/'best.pt'),'results.csv':copy(slot/'results.csv',folder/'results.csv')}
    atomic_json(done,dict(epoch=n,files=files,gpu=GPU))
    print('Saved',folder,n)

if __name__=='__main__':
    tag=sys.argv[1]
    if tag=='prepare':prepare()
    else:
        try:train(tag,int(sys.argv[2]) if len(sys.argv)>2 else (2 if SMALL else BATCH[tag]))
        except torch.cuda.OutOfMemoryError:sys.exit(42)
