"""Split suspicious links offline. No labels, team or per-clip overrides."""
import numpy as np
import pandas as pd

def candidates(p,features,gmc):
    assert not p.duplicated(['frame','track_id']).any()
    assert len(p)==len(features)
    G=np.tile(np.eye(3),(len(gmc),1,1))
    for i in range(1,len(G)):G[i,:2]=gmc[i]@G[i-1]
    inv=np.linalg.inv(G)
    foot=np.c_[(p.x1+p.x2)/2,p.y2,np.ones(len(p))]
    height=(p.y2-p.y1).to_numpy().clip(10)
    raw=p.track_id_raw.to_numpy()
    frames=p.frame.to_numpy()
    rows=[]
    for tid,q in p.groupby('track_id'):
        idx=q.sort_values('frame').index.to_numpy()
        for k in np.flatnonzero((np.diff(frames[idx])>1)|(np.diff(raw[idx])!=0))+1:
            i,j=idx[k-1:k+1]
            a,b=frames[i],frames[j]
            warp=G[b]@inv[a]
            jump=np.linalg.norm((warp@foot[i]-foot[j])[:2])/max(height[j],height[i]*np.linalg.norm(warp[:2,1]))
            x,y=features[idx[max(0,k-12):k]],features[idx[k:k+12]]
            def summary(v):
                kit=v[np.isfinite(v[:,:3]).all(1),:3]
                emb=v[np.isfinite(v[:,6:]).all(1),6:]
                if not len(emb):return np.zeros(512),None
                z=(emb/np.maximum(np.linalg.norm(emb,axis=1,keepdims=True),1e-9)).mean(0)
                return z/max(1e-9,np.linalg.norm(z)),np.median(kit,0) if len(kit)>=3 else None
            u,c=summary(x)
            v,d=summary(y)
            dist=1-u@v if u.any() and v.any() else np.nan
            color=np.linalg.norm(c-d) if c is not None and d is not None else np.nan
            rows.append((tid,i,j,a,b,b-a,raw[i],raw[j],jump,dist,color,min(len(x),len(y))))
    return pd.DataFrame(rows,columns='track i j start end gap raw1 raw2 jump dist color support'.split())

def correct(p,c,mode):
    ids=p.track_id.copy()
    if mode=='raw':return p.track_id_raw.copy()
    if mode=='base' or c.empty:return ids
    motion=(c.jump>.65+.245*c.gap)&(c.gap<=50)
    look=(c.support>=5)&((c.dist>.40)|((c.dist>.25)&(c.color>24)))
    change=c.raw1.ne(c.raw2)
    mask={'motion':motion,'appearance':look&change,'guard':motion|(look&(change|(c.gap>=6)))}[mode]
    cuts=c[mask].sort_values(['track','end'])
    for num,row in enumerate(cuts.itertuples(),int(ids.max())+1):
        ids.loc[(p.track_id==row.track)&(p.frame>=row.end)]=num
    assert not p.assign(track_id=ids).duplicated(['frame','track_id']).any()
    return ids
