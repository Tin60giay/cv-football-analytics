from pathlib import Path
import pandas as pd
import numpy as np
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
    v=pd.read_csv(base.parents[2]/'experiments/v8_screen/cache'/f'{seq}_ball_trajectory.csv').set_index('frame').reindex(range(750))
    xy=np.stack([(v.x1+v.x2)*.5,(v.y1+v.y2)*.5],axis=1)
    def hits(xy):
        return np.array([np.linalg.norm(gt[t]-p,axis=1).min()<=8 if t in gt else False for t,p in enumerate(xy)])
    base_hits=hits(xy)
    for name,z in group.groupby('model'):
        pt=z.set_index('frame').reindex(range(750))[['x','y']].to_numpy()
        for tag,loc in [('v7',xy),('v7+'+name,np.where(np.isnan(xy),pt,xy))]:
            rows.append(dict(seq=seq,model=tag,gt=len(g),pred=np.isfinite(loc[:,0]).sum(),tp8=hits(loc).sum(),new=(hits(pt)&~base_hits).sum() if tag!='v7' else 0))
q=pd.DataFrame(rows).drop_duplicates().groupby('model')[['gt','pred','tp8','new']].sum()
q['F1_8']=2*q.tp8/(q.pred+q['gt'])
print(q)
q.to_csv(base/'fallback.csv')
