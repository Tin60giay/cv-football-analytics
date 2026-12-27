import pandas as pd
import numpy as np
from pathlib import Path
import sys
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parents[2]/'src'))
from cvfootball.data import SoccerData
d=SoccerData(base.parents[3])
a=pd.read_csv(base/'predictions_512.csv')
assert len(a)==6000
rows=[]
for seq,group in a.groupby('seq'):
    g=d.gt(seq).query('cls=="ball"')
    gt={t:np.stack([z.x+z.w/2,z.y+z.h/2],axis=1) for t,z in g.groupby('frame')}
    for name,z in group.groupby('model'):
        for limit in [0,3,6]:
            pts=z.sort_values('frame')[['x','y']].to_numpy(copy=True)
            available=np.where(~np.isnan(pts[:,0]))[0]
            for i,j in zip(available,available[1:]):
                if 1<j-i<=limit+1 and np.linalg.norm(pts[i]-pts[j])<50*(j-i):
                    pts[i+1:j]=np.linspace(pts[i],pts[j],j-i+1)[1:-1]
            ds=np.array([np.linalg.norm(gt[t]-p,axis=1).min() if t in gt else np.nan for t,p in enumerate(pts)])
            n=int(np.isfinite(pts[:,0]).sum())
            hit=int((ds<=8).sum())
            rows.append(dict(seq=seq,model=name,gap=limit,gt=len(g),pred=n,tp8=hit))
q=pd.DataFrame(rows).groupby(['model','gap'])[['gt','pred','tp8']].sum()
q['P8']=q.tp8/q.pred
q['R8']=q.tp8/q['gt']
q['F1_8']=2*q.tp8/(q.pred+q['gt'])
print(q)
q.to_csv(base/'interpolation.csv')

