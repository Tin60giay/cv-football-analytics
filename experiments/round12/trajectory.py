"""Pairwise offline crossing repair. Inputs are predictions only."""
import numpy as np
import pandas as pd

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)

def proposals(p,x,gmc,H=None):
    assert p.index.equals(pd.RangeIndex(len(p))) and len(x)==len(p)
    assert not p.duplicated(['frame','track_id']).any()
    f=p.frame.to_numpy()
    G=np.tile(np.eye(3),(len(gmc),1,1))
    for t in range(1,len(G)):G[t,:2]=gmc[t]@G[t-1]
    h=(p.y2-p.y1).to_numpy().clip(8)
    foot=np.c_[(p.x1+p.x2)/2,p.y2,np.ones(len(p))]
    xy=(np.linalg.inv(G)[f]@foot[:,:,None])[:,:2,0]
    scale=h/np.linalg.norm(G[f,:2,1],axis=1).clip(.01)
    pitch=np.full_like(xy,np.nan)
    if H is not None:
        # NBJW matrices use half-resolution inputs.
        v=H[f]@(foot*[.5,.5,1])[:,:,None]
        pitch=v[:,:2,0]/v[:,2,0:1]
        pitch[(np.abs(pitch-[52.5,34])>[58,39]).any(1)]=np.nan
    ids=p.track_id.to_numpy()
    group={key:np.array(idx)[np.argsort(f[idx])] for key,idx in p.groupby('track_id').indices.items()}
    # Include nearby pairs even if one detection is missing during overlap.
    pairs={}
    for t,ix in p[p.cls!='referee'].groupby('frame').groups.items():
        ix=np.asarray(ix)
        delta=foot[ix,None,:2]-foot[None,ix,:2]
        d=np.linalg.norm(delta,axis=2)/np.maximum(h[ix,None],h[None,ix])
        for i,j in zip(*np.where(np.triu(d<.86,1))):
            a,b=sorted((ids[ix[i]],ids[ix[j]]))
            pairs.setdefault((a,b),[]).append((t,d[i,j]))
    def view(key,t,side):
        rows=group[key]
        dt=(f[rows]-t)*side
        return rows[(dt>=4)&(dt<=18)]
    def model(y,t):
        # Slope plus a small acceleration correction based on the two halves.
        u=t-t.mean()
        vel=u@y/(u@u)
        center=y.mean(0)-t.mean()*vel
        half=len(y)//2
        def slope(i):
            w=t[i]-t[i].mean()
            return w@y[i]/max(1,w@w)
        acc=(slope(slice(half,None))-slope(slice(None,half)))/(t[half:].mean()-t[:half].mean())
        return center,vel,acc
    def errors(pos,windows,t,norm):
        z=[model(pos[i]/norm,f[i]-t) for i in windows]
        def cost(i,j,accel):
            a,u,r=z[i];b,v,s=z[j]
            if accel:
                u=u+np.clip(r*3,-.025,.025)
                v=v-np.clip(s*3,-.025,.025)
            return np.linalg.norm(a-b)+6*np.linalg.norm(u-v)
        def gap(k):
            return (cost(0,2,k)+cost(1,3,k)-cost(0,3,k)-cost(1,2,k))/2
        return gap(False),gap(True),max(cost(0,3,False),cost(1,2,False))
    def appearance(i):
        feat=x[i,6:]
        ok=np.isfinite(feat).all(1)
        lab=x[i,:3]
        good=np.isfinite(lab).all(1)
        return (unit(unit(feat[ok]).mean(0)) if ok.sum()>=3 else None,
                np.median(lab[good],0) if good.sum()>=3 else None)
    rows=[]
    for (a,b),samples in pairs.items():
        ts=np.array(samples)
        for block in np.split(ts,np.flatnonzero(np.diff(ts[:,0])>15)+1):
            t=int(block[block[:,1].argmin(),0])
            windows=[view(k,t,side) for side in [-1,1] for k in [a,b]]
            if any(len(i)<7 or np.min(abs(f[i]-t))>9 for i in windows):continue
            if max(h[i].mean() for i in windows)>1.65*min(h[i].mean() for i in windows):continue
            norm=np.median(scale[np.concatenate(windows)])
            gain,acc,err=errors(xy,windows,t,norm)
            field=np.nan
            if np.isfinite(pitch[np.concatenate(windows)]).all():
                field=errors(pitch,windows,t,1.8)[0]
            feats=[appearance(i) for i in windows]
            def contrast(k):
                l,r,u,v=[e[k] for e in feats]
                if any(y is None for y in (l,r,u,v)):return np.nan
                dist=lambda a,b:1-a@b if k==0 else np.linalg.norm(a-b)
                return (dist(l,u)+dist(r,v)-dist(l,v)-dist(r,u))/2
            long=[]
            for side in [-1,1]:
                for key in [a,b]:
                    ix=group[key]
                    dt=(f[ix]-t)*side
                    long.append(ix[(dt>=8)&(dt<=30)])
            extended=np.nan
            if min(map(len,long))>=12:
                extended=errors(xy,long,t,norm)[0]
            rows.append((t,a,b,block[:,1].min(),gain,acc,field,err,contrast(0),contrast(1),extended))
    return pd.DataFrame(rows,columns='frame a b distance gain acceleration pitch error reid color extended'.split())

def resolve(p,e,mode):
    ids=p.track_id.to_numpy().copy()
    if e.empty:return pd.Series(ids),e
    score=e.gain.copy()
    if mode!='speed':score=.5*(score+e.acceleration)
    if mode in ('field','hybrid','balanced','strict','loose'):
        score=.75*score+.25*e.pitch.fillna(score).clip(-2,2)
    if mode in ('hybrid','balanced','strict','loose'):
        score+=e.reid.fillna(0)*2+e.color.fillna(0).clip(-40,40)*.008
    mask=(score>{'strict':.8,'loose':.22}.get(mode,.42))&(e.error<1.2)&(e.distance<.68)
    if mode in ('balanced','strict','loose'):
        mask&=(e.reid.fillna(0)>-.045)&(e.color.fillna(0)>-10)&(e.gain>.12)
    if mode.startswith('multi'):
        long=e.extended.fillna(e.gain)
        score=.45*e.gain+.20*e.acceleration+.35*long+1.5*e.reid.fillna(0)+.005*e.color.fillna(0).clip(-40,40)
        mask=(e.gain>0)&(e.error<1.25)&(e.distance<.6)&(e.reid.fillna(0)>-.06)&(score>float(mode[5:])/100)
    accepted=[]
    for i,r in e[mask].sort_values('frame').iterrows():
        t=int(r.frame)
        if any(abs(t-e.frame.at[j])<=22 and {r.a,r.b}&{e.a.at[j],e.b.at[j]} for j in accepted):continue
        # Permute all later labels bijectively, including later gaps.
        ia=p.index[(p.track_id==r.a)&(p.frame==t)][0]
        ib=p.index[(p.track_id==r.b)&(p.frame==t)][0]
        a,b=ids[ia],ids[ib]
        tail=p.frame.to_numpy()>=t
        left,right=(ids==a)&tail,(ids==b)&tail
        ids[left]=b
        ids[right]=a
        accepted.append(i)
    result=pd.Series(ids,index=p.index)
    assert not p.assign(track_id=result).duplicated(['frame','track_id']).any()
    return result,e.loc[accepted].assign(score=score.loc[accepted])
