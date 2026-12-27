"""Offline path cover on motion-split segments, no labels."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

def edges(p,ids,feat,gmc):
    G=np.tile(np.eye(3),(len(gmc),1,1))
    for t in range(1,len(G)):G[t,:2]=gmc[t]@G[t-1]
    inv=np.linalg.inv(G)
    f=p.frame.to_numpy()
    xy=np.c_[(p.x1+p.x2)/2,p.y2,np.ones(len(p))]
    height=(p.y2-p.y1).to_numpy().clip(8)
    origin=p.track_id.to_numpy()
    def endpoint(ix):
        t=f[ix[0]]
        sample=ix[np.abs(f[ix]-t)<=10]
        dt=f[sample]-t
        point=(G[t]@inv[f[sample]]@xy[sample,:,None])[:,:2,0]
        speed=(dt@(point-xy[ix[0],:2]))/max(dt@dt,1)
        v=feat[ix[:25]]
        col=v[np.isfinite(v[:,:3]).all(1),:3]
        emb=v[np.isfinite(v[:,6:]).all(1),6:]
        if len(emb):
            a=(emb/np.maximum(np.linalg.norm(emb,axis=1,keepdims=True),1e-9)).mean(0)
            a=a/max(np.linalg.norm(a),1e-9)
        else:a=None
        return ix[0],speed,a,np.median(col,0) if len(col)>=2 else None
    parts={i:q.sort_values('frame').index.values for i,q in p.groupby(ids)}
    heads={i:endpoint(x) for i,x in parts.items()}
    rows=[]
    for i,ix in parts.items():
        a,u,r,c=endpoint(ix[::-1])
        for j,(b,v,s,d) in heads.items():
            gap=f[b]-f[a]
            if not 1<=gap<=180 or r is None or s is None:continue
            warp=G[f[b]]@inv[f[a]]
            h1=height[a]*np.linalg.norm(warp[:2,1])
            h=max(h1,height[b])
            delta=(xy[b]-warp@xy[a])[:2]
            jump=np.linalg.norm(delta)/h
            # Never immediately reverse a round 9 cut.
            if jump>.65+.245*gap or min(h1,height[b])<.45*h:continue
            vel=(warp[:2,:2]@u+v)/2
            miss=np.linalg.norm(delta-min(15,gap)*vel)/h
            dist=1-r@s
            kit=np.linalg.norm(c-d) if c is not None and d is not None else np.nan
            rows.append((i,j,a,b,gap,jump,miss,dist,kit,origin[a]==origin[b],min(len(ix),len(parts[j]))))
    return pd.DataFrame(rows,columns='src dst a b gap jump miss dist kit parent support'.split())

def join(ids,e,mode):
    # Optional unmatched endpoints have zero reward. Forward time prevents cycles.
    keys=np.unique(ids)
    n=len(keys)
    cost=np.zeros((n,n))
    motion=np.minimum(e.miss,e.jump*1.3)/(.32+.105*e.gap)
    color=e.kit.fillna(10).clip(0,45)/100
    score=.50-e.dist-color-.14*motion-.0018*e.gap+.16*e.parent
    ok=(e.dist<.39)&(e.kit.fillna(0)<36)&(e.gap<=65)
    if mode=='return':ok=e.parent&(e.dist<.33)&(e.kit.fillna(0)<30)
    if mode=='strict':score-=.10
    if mode=='wide':score+=.08
    if mode=='global':ok=(e.dist<.41)&(e.kit.fillna(0)<40)
    if mode=='safe':ok&=(e.support>=4)&((motion<1.3)|e.parent)
    u,v=np.searchsorted(keys,e.src),np.searchsorted(keys,e.dst)
    cost[u,v]=np.where(ok,score.clip(lower=0),0)
    a,b=linear_sum_assignment(-cost)
    pred={keys[j]:keys[i] for i,j in zip(a,b) if cost[i,j]>0}
    chosen=e[e.dst.map(pred)==e.src].copy()
    chosen['score']=score.loc[chosen.index]
    def first(i):
        while i in pred:i=pred[i]
        return i
    new=ids.map({i:first(i) for i in keys})
    assert ids.nunique()-new.nunique()==len(chosen)
    return new,chosen
