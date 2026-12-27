from pathlib import Path
import sys, cv2, yaml, torch, numpy as np, pandas as pd, time, argparse
from concurrent.futures import ThreadPoolExecutor

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here/'upstream/src'),str(here.parents[2]/'src')]
from cvfootball.data import SoccerData
from models import build_model

def load_model(name):
    y='wasb' if name=='wasb' else 'tracknetv2'
    cfg=yaml.safe_load((here/f'upstream/src/configs/model/{y}.yaml').read_text())
    class Attr(dict): __getattr__=dict.__getitem__
    def convert(d): return Attr({k:convert(v) for k,v in d.items()}) if isinstance(d,dict) else d
    cfg=convert(cfg)
    m=build_model({'model':cfg})
    state=torch.load(here/f'{name}.pt',map_location='cpu',weights_only=True)['model_state_dict']
    m.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()})
    return m.eval().cuda().to(memory_format=torch.channels_last)

def blob(h,previous,ratio):
    maximum=h.max()
    if maximum <= .5: return None, maximum, 0
    _,labels=cv2.connectedComponents((h>.5).astype('uint8'))
    ys,xs=np.where(labels>0)
    ids=labels[ys,xs]
    weights=h[ys,xs]
    scores=np.bincount(ids,weights=weights)[1:]
    pos=np.stack([np.bincount(ids,weights=weights*c)[1:]/scores*ratio for c in (xs,ys)],axis=-1)
    if previous is not None: scores[np.linalg.norm(pos-previous,axis=1)>=300]=0
    j=scores.argmax()
    return (pos[j] if scores[j] else None),maximum,scores[j]

def score(df):
    res=[]
    for (model,seq),z in df.groupby(['model','seq']):
        hits=int((z.distance<=8).sum())
        n=int(z.x.count())
        g=int(z.ngt.sum())
        res.append(dict(model=model,seq=seq,frames=len(z),gt=g,pred=n,tp8=hits,precision8=hits/max(n,1),recall8=hits/max(g,1),
                        **{f'f1_{i}':2*(z.distance<=i).sum()/max(n+g,1) for i in [4,8,12]}))
    return pd.DataFrame(res)

@torch.inference_mode()
def run(seqs,models,width,n):
    cv2.setNumThreads(1)
    data=SoccerData(here.parents[3])
    models={name:load_model(name) for name in models}
    stats=[]
    height=width*9//16
    ratio=1920/width
    tr=np.array([[1/ratio,0,0],[0,1/ratio,0]])
    mu=torch.tensor([.485,.456,.406],device='cuda')
    sd=torch.tensor([.229,.224,.225],device='cuda')
    for seq in seqs:
        start=time.perf_counter()
        gt=data.gt(seq).query("cls=='ball'")
        centers={t:np.stack([g.x+g.w*.5,g.y+g.h*.5],axis=1) for t,g in gt.groupby('frame')}
        def load(t):
            frame=data.image(seq,t)
            assert frame.shape[:2]==(1080,1920)
            return cv2.warpAffine(frame,tr,(width,height))[:,:,::-1].copy()
        last={k:None for k in models}
        with ThreadPoolExecutor(4) as pool:
            imgs=pool.map(load,range(n))
            for idx in range(0,n,9):
                batch=np.stack([next(imgs) for i in range(min(9,n-idx))])
                x=(torch.from_numpy(batch).cuda().float()/255-mu)/sd
                x=x.reshape(-1,3,height,width,3).permute(0,1,4,2,3).reshape(-1,9,height,width).contiguous(memory_format=torch.channels_last)
                for tag,m in models.items():
                    with torch.autocast('cuda'): logits=m(x)[0]
                    maps=logits.float().sigmoid().cpu().numpy().reshape(-1,height,width)
                    for t,h in enumerate(maps,idx):
                        xy,p,s=blob(h,last[tag],ratio)
                        last[tag]=xy
                        nc=len(centers.get(t,[]))
                        d=np.linalg.norm(centers[t]-xy,axis=1).min() if nc and xy is not None else np.nan
                        u,v=xy if xy is not None else (np.nan,np.nan)
                        stats.append(dict(seq=seq,model=tag,frame=t,x=u,y=v,peak=p,score=s,ngt=nc,distance=d))
        df=pd.DataFrame(stats)
        summary=score(pd.concat([df,df.assign(seq='total')],ignore_index=True))
        df.to_csv(here/f'predictions_{width}.csv',index=False)
        summary.to_csv(here/f'scores_{width}.csv',index=False)
        print(seq,time.perf_counter()-start,summary.to_string(index=False),flush=True)
    data.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seqs',nargs='+',default=['151','157','163','170'])
    p.add_argument('--width',type=int,default=512)
    p.add_argument('--models',nargs='+',default=['wasb','track'])
    p.add_argument('--n',type=int,default=750)
    a=p.parse_args()
    run(['SNMOT-'+i for i in a.seqs],a.models,a.width,a.n)

