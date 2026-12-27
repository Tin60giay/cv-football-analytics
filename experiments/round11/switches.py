"""Offline internal switch discovery. All inputs are predictions."""
import numpy as np
import pandas as pd
from relink import edges,join

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)

def contacts(p):
    contact=np.zeros(len(p))
    partner=np.full(len(p),-1,dtype=int)
    boxes=p[['x1','y1','x2','y2']].to_numpy(float)
    for ix in p.groupby('frame').indices.values():
        a=boxes[ix]
        area=(a[:,2:]-a[:,:2]).prod(1)
        inter=(np.minimum(a[:,None,2:],a[None,:,2:])-np.maximum(a[:,None,:2],a[None,:,:2])).clip(0).prod(2)
        iou=inter/np.maximum(1,area[:,None]+area[None,:]-inter)
        np.fill_diagonal(iou,0)
        contact[ix]=iou.max(1)
        partner[ix]=ix[iou.argmax(1)]
    return contact,partner

def peaks(p,nine,x):
    # Look for a persistent change in appearance around a player crossing.
    overlap,neighbor=contacts(p)
    rows=[]
    feat=unit(np.nan_to_num(x[:,6:].astype(float)))
    frames=p.frame.to_numpy()
    conf=p.conf.to_numpy()
    raw=p.track_id_raw.to_numpy()
    starts=p.frame.groupby(p.track_id_raw).transform('min').values
    ends=p.frame.groupby(p.track_id_raw).transform('max').values
    for tid,group in p.groupby(nine):
        ix=group.sort_values('frame').index.to_numpy()
        if len(ix)<24:continue
        z=feat[ix]
        sums=np.vstack([np.zeros(z.shape[1]),z.cumsum(0)])
        k=np.arange(12,len(ix)-11)
        left=sums[k]-sums[k-12]
        right=sums[k+12]-sums[k]
        dist=1-(unit(left)*unit(right)).sum(1)
        valid=(np.linalg.norm(left,axis=1)>6)&(np.linalg.norm(right,axis=1)>6)
        valid&=(frames[ix[k]]-frames[ix[k-1]]==1)&(frames[ix[k+11]]-frames[ix[k-12]]<=29)
        for pos in np.flatnonzero(valid&(dist>=.10)):
            t=k[pos]
            if dist[pos]<max(dist[max(0,pos-6):pos+7]):continue
            a,b=ix[t-1],ix[t]
            win=ix[t-4:t+4]
            near=win[overlap[win].argmax()]
            # Compare the outside 8 samples, beyond the crowded frames.
            l,r=z[t-12:t-4].mean(0),z[t+4:t+12].mean(0)
            far=1-unit(l)@unit(r)
            adj=neighbor[win]
            handoff=(overlap[win]>=.10)&((np.abs(starts[adj]-frames[b])<=4)|(np.abs(ends[adj]-frames[b])<=4))
            if handoff.any():near=win[np.argmax(overlap[win]*handoff)]
            rows.append([tid,a,b,frames[b],dist[pos],far,overlap[near],conf[win].min(),neighbor[near],raw[a]==raw[b],handoff.any()])
    return pd.DataFrame(rows,columns='segment a b frame dist far overlap low_conf neighbor same_raw handoff'.split())

def select(events,mode):
    threshold={'loose':.16,'medium':.20,'strict':.24,'cross':.20,'repair':.20,'cautious':.24,'handoff':.20,'both':.24,'both20':.20,'strong':.24,'flex':.16}[mode]
    valid=(events.dist>=threshold)&(events.far>=threshold*.8)&(events.overlap>=.12)
    if mode in ('cross','repair','cautious','handoff','strong','flex','both','both20'):
        valid&=(events.low_conf<.65)&events.same_raw
    if mode in ('handoff','strong','flex','both','both20'):valid&=events.handoff
    keep=[]
    for i,r in events[valid].sort_values('dist',ascending=False).iterrows():
        if not any(r.segment==a and abs(r.frame-b)<24 for a,b,_ in keep):
            keep.append((r.segment,r.frame,i))
    return events.loc[[i for _,_,i in keep]].sort_values('frame')

def repair(p,x,gmc,nine,events,mode):
    selected=select(events,mode)
    f=p.frame.to_numpy()
    ids=nine.copy()
    breaks=set(selected.b)
    # Optionally free the other participant's raw run from remote GTA links.
    if mode in ('repair','cautious','handoff','strong','flex','both','both20'):
        for r in selected.itertuples():
            nearby={nine.iat[r.neighbor]}
            if mode.startswith('both'):
                # Also free the other branch of a crossing when it ends immediately before it.
                for i in [r.a,r.b]:
                    ref=p.loc[i,['x1','y1','x2','y2']].values.astype(float)
                    same=p[p.frame==f[i]]
                    a=same[['x1','y1','x2','y2']].values
                    area=(a[:,2:]-a[:,:2]).prod(1)
                    inter=(np.minimum(a[:,2:],ref[2:])-np.maximum(a[:,:2],ref[:2])).clip(0).prod(1)
                    near=(inter/np.maximum(1,area)>.12)
                    for j in same.index[near]:
                        if nine.iat[j]==r.segment:continue
                        times=f[p.track_id_raw.values==p.track_id_raw.iat[j]]
                        if min(abs(times.min()-r.frame),abs(times.max()-r.frame))<=4:nearby.add(nine.iat[j])
            for other in nearby:
                idx=np.flatnonzero(nine.values==other)
                idx=idx[np.argsort(f[idx])]
                for k in np.flatnonzero(np.diff(f[idx])>10)+1:
                    if min(abs(f[idx[k]]-r.frame),abs(f[idx[k-1]]-r.frame))<=12:
                        breaks.add(idx[k])
    for num,i in enumerate(sorted(breaks,key=lambda j:f[j]),int(nine.max())+1):
        ids.loc[(nine==nine.iat[i])&(f>=f[i])]=num
    e=edges(p,ids,x,gmc)
    if not selected.empty:
        # Exclude the suspected edge even when both halves share a GTA parent.
        forbidden={(ids.at[r.a],ids.at[r.b]) for r in selected.itertuples()}
        e=e.loc[[pair not in forbidden for pair in zip(e.src,e.dst)]]
    result,links=join(ids,e,'global')
    assert not p.assign(track_id=result).duplicated(['frame','track_id']).any()
    return result,selected,links
