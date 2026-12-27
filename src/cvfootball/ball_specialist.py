"""Isolated ball experiment. Main four-role detector remains unchanged.

Training crops are constructed from TRAIN annotations only. VAL/regression retain
full frames and original ball annotations. Class 0 here means BALL, never PLAYER.
"""
from pathlib import Path
import hashlib
import json
import os
import numpy as np
from .data import atomic_json


def crop_labels(boxes, crop, min_visible=.8):
    """Keep ball centers inside crop and >= 80% of original area; YOLO class 0."""
    x,y,w,h=map(float,crop);lines=[]
    for a,b,c,d in np.asarray(boxes).reshape(-1,4):
        if min_visible>0 and (not x<=(a+c)/2<x+w or not y<=(b+d)/2<y+h):continue
        aa,bb,cc,dd=max(a,x),max(b,y),min(c,x+w),min(d,y+h)
        area=max(c-a,0)*max(d-b,0)
        visible=max(cc-aa,0)*max(dd-bb,0)
        if area<=0 or visible<=0 or visible<min_visible*area:continue
        values=[((aa+cc)/2-x)/w,((bb+dd)/2-y)/h,(cc-aa)/w,(dd-bb)/h]
        lines.append('0 '+' '.join(f'{v:.8f}' for v in values))
    return '\n'.join(lines)


def prepare_ball_dataset(data,config,output,smoke=False):
    import cv2
    output=Path(output)
    a,b,c=[set(config[k]) for k in ('train_games','val_games','regression_games')]
    if a&b or a&c or b&c:raise ValueError('Ball dataset game splits overlap')
    spec=dict(version=1,train_games=config['train_games'],val_games=config['val_games'],
        regression_games=config['regression_games'],train_step=50 if smoke else config['train_step'],
        val_step=75 if smoke else config['val_step'],regression_step=75 if smoke else config['regression_step'],
        crops_per_clip=2 if smoke else config.get('ball_crops_per_clip',25),seed=config['seed'],
        fingerprints=getattr(data,'fingerprints',None),smoke=smoke)
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
    dest=output/key;manifest=dest/'manifest.json'
    if manifest.exists():
        saved=json.loads(manifest.read_text())
        for split,count in saved['counts'].items():
            for folder,suffix in [('images','jpg'),('labels','txt')]:
                if len(list((dest/folder/split).glob('*.'+suffix)))!=count:raise RuntimeError('Incomplete ball dataset cache')
        return dest/'data.yaml',saved
    rng=np.random.default_rng(config['seed']);counts={};records=[]
    for split,games,step in [('train',config['train_games'],spec['train_step']),
                             ('val',config['val_games'],spec['val_step']),
                             ('test',config['regression_games'],spec['regression_step'])]:
        seqs=sorted(q for q,m in data.clips.items() if m['game'] in games)
        if smoke:seqs=[next(q for q in seqs if data.clips[q]['game']==game) for game in sorted(games)]
        idir=dest/'images'/split;ldir=dest/'labels'/split
        idir.mkdir(parents=True,exist_ok=True);ldir.mkdir(parents=True,exist_ok=True);counts[split]=0
        for seq in seqs:
            m=data.clips[seq];w,h,n=[int(m['info'][k]) for k in ('imwidth','imheight','seqlength')]
            balls=data.gt(seq).query("cls == 'ball'");byframe=dict(tuple(balls.groupby('frame')))
            def put(frame,kind,crop=None,index=0):
                g=byframe.get(frame,balls.iloc[:0]);boxes=g[['x1','y1','x2','y2']].to_numpy()
                name=f'{seq}_{frame+1:06d}'+(f'_crop{index}' if crop is not None else '')
                label=crop_labels(boxes,crop or (0,0,w,h),min_visible=.8 if crop is not None else 0.)
                if crop is None:(idir/(name+'.jpg')).write_bytes(data.image_bytes(seq,frame))
                else:
                    x,y,cw,ch=crop;img=data.image(seq,frame)[y:y+ch,x:x+cw]
                    if not cv2.imwrite(str(idir/(name+'.jpg')),img):raise IOError(name)
                (ldir/(name+'.txt')).write_text(label,encoding='utf-8');counts[split]+=1
                records.append(dict(split=split,seq=seq,frame=frame,kind=kind,labels=len(label.splitlines())))
            for frame in range(0,n,step):put(frame,'full')
            if split=='train' and len(balls):
                frames=sorted(byframe)
                chosen=[frames[i] for i in np.linspace(0,len(frames)-1,min(spec['crops_per_clip'],len(frames)),dtype=int)]
                for index,frame in enumerate(chosen):
                    row=byframe[frame].iloc[0];side=int(min(w,h)*rng.uniform(.4,.65))
                    # Random object location within context: no center-only shortcut.
                    x=int(np.clip((row.x1+row.x2)/2-side*rng.uniform(.2,.8),0,w-side))
                    y=int(np.clip((row.y1+row.y2)/2-side*rng.uniform(.2,.8),0,h-side))
                    put(frame,'train_ball_context',(x,y,side,side),index)
            print(f'Ball dataset {split}: {seq} | total {counts[split]}',flush=True)
    text=f'path: {dest.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: ball\n'
    (dest/'data.yaml').write_text(text,encoding='utf-8')
    result=dict(spec=spec,counts=counts,records=records,semantic_names=['ball'],
        note='Only TRAIN has crops. VAL/test are original full frames, including ball-negative frames.')
    atomic_json(manifest,result)
    return dest/'data.yaml',result


def build_p2_config(output):
    """Preserve YOLO11s layers 0..22; append stride-4 branch, new one-class Detect.

    Reads the official installed Ultralytics YAML. This architecture is an
    experiment, not a claim of improved AP. New P2/Detect parameters need training.
    """
    import copy
    import ultralytics
    from ultralytics.utils import YAML
    source=Path(ultralytics.__file__).parent/'cfg/models/11/yolo11.yaml'
    cfg=copy.deepcopy(YAML.load(source));cfg['nc']=1;cfg['scale']='s'
    cfg['head']=cfg['head'][:-1]+[[16,1,'nn.Upsample',[None,2,'nearest']],
        [[-1,2],1,'Concat',[1]],[-1,2,'C3k2',[128,False]],[[25,16,19,22],1,'Detect',['nc']]]
    path=Path(output)/'yolo11s-ball-p2.yaml';path.parent.mkdir(parents=True,exist_ok=True)
    YAML.save(path,cfg)
    return path


class FourRoleEnsemble:
    """Drop base balls only if specialist passed VAL; map specialist class 0 -> 3."""
    names={0:'player',1:'goalkeeper',2:'referee',3:'ball'}
    def __init__(self,base,specialist=None):self.base=base;self.specialist=specialist
    def predict(self,images,**kwargs):
        import torch
        from ultralytics.engine.results import Results
        stream=kwargs.pop('stream',False)
        base=self.base.predict(images,stream=False,classes=None,**kwargs)
        if self.specialist is None:return iter(base) if stream else base
        extra=self.specialist.predict(images,stream=False,classes=None,**kwargs)
        out=[]
        for a,b in zip(base,extra):
            human=a.boxes.data[a.boxes.cls!=3].clone();ball=b.boxes.data.clone()
            if len(ball):ball[:,5]=3
            out.append(Results(a.orig_img,path=a.path,names=self.names,boxes=torch.cat([human,ball])))
        return iter(out) if stream else out
