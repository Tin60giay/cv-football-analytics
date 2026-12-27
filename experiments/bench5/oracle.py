"""Diagnostic only. Replace tracks by GSR boxes and teams while keeping estimated H."""
from metrics import *
stats=[];maps=[]
for s in clips:
    gt=pd.read_csv(out/f'{s}_truth.csv')
    gt['in_scope']=gt.x_m.between(0,105)&gt.y_m.between(0,68)
    d=gt[gt.in_scope&(gt.v<538)].copy()
    H=np.load(out/f'{s}_H.npy')
    d[XY]=np.nan
    for f,g in d.groupby('frame'):
        if not np.isfinite(H[f]).all():continue
        xy=geometry.project(H[f],g[['u','v']].values)
        ok=((xy>=0)&(xy<=[105,68])).all(1)
        d.loc[g.index[ok],XY]=xy[ok]
    a,m=compare(s+'_oracle',gt,d)
    stats+=a;maps+=m
a=pd.DataFrame(stats);m=pd.DataFrame(maps)
a.to_csv(out/'oracle_shape.csv',index=False)
m.to_csv(out/'oracle_heat.csv',index=False)
print(m[m['mode']=='demo'][['clip','team','overlap']])
print(m.groupby('mode').overlap.mean())
print(a[['center','width','depth','area','hull_iou']].mean())
