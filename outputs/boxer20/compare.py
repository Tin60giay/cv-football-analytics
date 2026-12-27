from pathlib import Path
import sys,json,io,zipfile,itertools
import numpy as np,pandas as pd
root=Path(__file__).resolve().parents[2];out=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src/cvfootball'))
from boxer_offline import trace
val=[151,157,163,170];test=[136,139,145]
raw={};gt={}
with zipfile.ZipFile(root/'colab_upload/V8/soccer_v8.zip') as z:
 for s in val+test:
    g=pd.read_csv(io.BytesIO(z.read(f'gt/SNMOT-{s}.csv'))).query("cls=='ball'")
    gt[s]=(g.frame.to_numpy(int),np.c_[g.x+g.w/2,g.y+g.h/2])
for k in ['Boxer','V8']:
 raw[k]={s:[[] for _ in range(750)] for s in gt}
 for s,f,x,y,u,w,h in json.loads((root/f'outputs/ball_review/full19/{k}.json').read_text()):
    raw[k][s][f].append(((x+u)/2,(y+w)/2,h))
 for frames in raw[k].values():
    for a in frames:a.sort(key=lambda r:-r[2])
def run(s,c):
 p,fill=trace(raw['Boxer'][s],raw['V8'][s],**c)
 f,g=gt[s];d=np.linalg.norm(g-p[f],axis=1)
 n=np.isfinite(p[:,0]).sum()
 return p,fill,dict(pred=n,gt=len(f),hits=len(np.unique(f[d<=8])),interp=fill.sum(),hit4=len(np.unique(f[d<=4])),hit12=len(np.unique(f[d<=12])))
def score(rows):
 a=pd.DataFrame(rows).sum()
 return round(200*a.hits/(a.pred+a['gt']),4)
cfg={'V8':dict(source='V8'),'Boxer base':dict(thr=0),'Boxer old':dict(),'Fusion old':dict(source='Both')}
grid=[]
for name in ['Boxer','Both']:
 for thr,scale,gap,w in itertools.product([.03,.05,.08],[10,22],[6,10],[.5,1] if name=='Both' else [1]):
    c=dict(source=name,thr=thr,scale=scale,gap=gap,weight=w,motion=True)
    grid.append((score([run(s,c)[2] for s in val]),c))
 cfg[name+' new']=max((r for r in grid if r[1]['source']==name),key=lambda r:r[0])[1]
pd.DataFrame([dict(val=f,**c) for f,c in grid]).to_csv(out/'grid.csv',index=False)
(out/'config.json').write_text(json.dumps(cfg,indent=2))
res=[];summary=[]
for k,c in cfg.items():
 rows=[]
 for s in val+test:
    p,fill,r=run(s,c);rows.append(r);res.append(dict(model=k,clip=s,**r))
    pd.DataFrame(dict(frame=range(750),x=p[:,0],y=p[:,1],interpolated=fill)).to_csv(out/f'{s}_{k}.csv',index=False)
 summary.append(dict(model=k,game9=score(rows[:4]),game8=score(rows[4:]),all7=score(rows)))
a=pd.DataFrame(summary);print(a);a.to_csv(out/'summary.csv',index=False)
assert list(a.all7.round(2)[:3])==[75.99,74.81,78.1]
pd.DataFrame(res).to_csv(out/'clips.csv',index=False)
for s in val+test:
 people=pd.read_csv(root/f'outputs/ablation7/chosen_tracks/SNMOT-{s}_v8.csv.gz')
 assert set(people.config)=={'C+V'}
 for k in ['Boxer base','Boxer new','Both new']:
    ball=pd.read_csv(out/f'{s}_{k}.csv').rename(columns={'x':'ball_x','y':'ball_y'})
    people.merge(ball,on='frame',how='outer',validate='many_to_one').to_csv(out/f'{s}_CV_{k}.csv.gz',index=False)
