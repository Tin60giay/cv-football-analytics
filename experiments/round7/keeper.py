"""Offline goalkeeper role and team. No labels, team names, clip IDs or look-up tables."""
import numpy as np
import pandas as pd
GK='goalkeeper'
def candidates(raw,q,lab,xy):
    z=pd.DataFrame(dict(id=raw.track_id,f=raw.frame,g=raw.cls.eq(GK).astype(float),
                        x=xy[:,0],y=xy[:,1],u=(raw.x1+raw.x2)/2))
    z['distance']=np.hypot(np.minimum(abs(z.x),abs(z.x-105)),z.y-34)
    z['near']=z.distance.lt(13).where(z.distance.notna()).astype(float)
    z['edge']=np.minimum(z.x,105-z.x)
    z['central']=(z.y-34).abs()
    z['closest']=z.distance.eq(z.groupby(['f',z.x>52.5]).distance.transform('min')).where(z.x.notna()).astype(float)
    t=z.groupby('id').agg(n=('f','size'),votes=('g','sum'),share=('g','mean'),x=('x','median'),
                        near=('near','mean'),edge=('edge','median'),central=('central','median'),
                        closest=('closest','mean'),valid=('distance','count'),dist=('distance','median'))
    # Robust jersey deviation relative to both outfield kit centers.
    v=pd.DataFrame(lab[:,:3]*[.25,1,1])
    tracks=v.groupby(z.id).median()
    centers=v[q.cls.eq('player') & q.team.isin([0,1])].groupby(q.team).median()
    t['kit']=0.
    if len(centers)==2:
        t['kit']=np.linalg.norm(tracks.values[:,None]-centers.values[None],axis=2).min(1)
    t['strong']=(t.share>=.5)&(t.n>=3)
    t['zone']=(t.n>=12)&(t.valid>=10)&(t.near>=.55)&(t.closest>=.50)&(t.central<=10)
    t['distinct']=(t.kit>=15)|(t.votes>=2)|(t.closest>=.88)
    t['score']=3*t.share+t.closest.fillna(0)+t.near.fillna(0)+t.kit.fillna(0).clip(0,35)/70
    return z,t
def roles(raw,q,z,t):
    masks={'v5':raw.cls.eq(GK),'v6':q.cls.eq(GK),'protect':q.cls.eq(GK)|raw.cls.eq(GK)}
    masks['vote']=z.id.map(t.strong)
    masks['zone']=z.id.map(t.strong|t.zone)
    masks['kit']=z.id.map(t.strong|(t.zone&t.distinct))
    masks['full']=masks['kit']|z.id.map((t.n>=5)&(t.votes>=3)&(t.share>=.16)&(t.dist<22)&(t.closest>=.60))
    # An offline link may join unrelated people. Do not extend a geometric
    # recovery through a distant segment just because the track ID is shared.
    masks['local']=masks['full'] & (z.id.map(t.strong)|z.distance.le(23)|z.g.eq(1))
    for method,flag in masks.items():
        p=(raw if method=='v5' else q).copy()
        if method in ('zone','kit','full','local'):
            # Keep no more than one candidate per goal in each frame.
            right=z.x.fillna(z.id.map(t.x)).gt(52.5)
            right=right.where(z.x.notna()|z.id.map(t.x).notna(),z.u>960)
            score=z.id.map(t.score)-z.distance.fillna(15).clip(0,50)*.035+z.g*.5
            ids=score[flag].groupby([z.f,right]).idxmax()
            flag=z.index.isin(ids)
        lost=p.cls.eq(GK)&~flag
        p.loc[lost,'cls']='player'
        p.loc[flag,'cls']=GK
        p.loc[flag,'team']=-1
        yield method,p

def teams(p,z,t):
    players=p.cls.eq('player')&p.team.isin([0,1])
    eligible=p.cls.eq(GK)
    # From player predictions only: side of the pitch defended by team 0.
    diffs={}
    for name,values in [('pixel',z.u),('pitch',z.x)]:
        for what in ['mean','median','min','max']:
            a=values[players].groupby([z.f,p.team]).agg(what).unstack().reindex(columns=[0,1])
            diffs[name+what]=a[1]-a[0]
    def orientation(v):
        v=v.dropna()
        return int(v.median()<0) if len(v) else -1
    tail=diffs['pitchmin']+diffs['pitchmax']
    left={'pixel':orientation(diffs['pixelmean']),'pitch':orientation(diffs['pitchmean']),
          'edge':orientation(tail),'median':orientation(diffs['pitchmedian'])}
    left['combined']=orientation(diffs['pitchmean']+.5*tail+.5*diffs['pitchmedian'])
    if left['combined']==-1:left['combined']=left['pixel']
    side=z.x[eligible].groupby(z.id).median()
    fallback=z.u[eligible].groupby(z.id).median()
    right=(side>52.5).where(side.notna(),fallback>960).astype(int)
    teams={name:(z.id.map(right).fillna(0).astype(int)^v).where(eligible,-1) for name,v in left.items()}
    # Nearest mean in 2D on the pitch, voting over each track.
    for name,coords in [('nearest',z[['x','y']]),('image',pd.DataFrame({'x':z.u,'y':p.y2}))]:
        ds=[]
        for k in [0,1]:
            mask=players & p.team.eq(k)
            center=coords[mask].groupby(z.f).mean().reindex(z.f)
            ds.append(np.linalg.norm(coords.values-center.values,axis=1))
        delta=pd.Series(ds[0]-ds[1],index=z.index)
        v=delta[eligible].groupby(z.id).median()
        teams[name]=z.id.map((v>0).astype(int).where(v.notna(),-1)).fillna(-1).where(eligible,-1)
    return teams,left
