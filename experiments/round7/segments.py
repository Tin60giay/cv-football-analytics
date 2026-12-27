"""Second pass developed on previously seen clips. Split GTA joins for role decisions only."""
from keeper import *
def segment(raw,q,lab,xy):
    x=pd.Series(xy[:,0]);y=pd.Series(xy[:,1])
    jump=np.hypot(x.groupby(raw.track_id).diff(),y.groupby(raw.track_id).diff())>14
    gap=raw.frame.groupby(raw.track_id).diff()>10
    part=(jump|gap).groupby(raw.track_id).cumsum()
    ids=pd.MultiIndex.from_arrays([raw.track_id,part]).factorize()[0]
    r=raw.assign(track_id=ids)
    z,t=candidates(r,q,lab,xy)
    # Allow a keeper advancing beyond the penalty area when isolated from both kits.
    spatial=(t.near>=.55)&(t.closest>=.5)&(t.valid>=4)&(t.central<10)
    advanced=(t.closest>=.92)&(t.dist<30)&(t.central<10)&(t.kit>=20)&(t.valid>=15)
    promote=t.strong|(spatial & ((t.kit>13)|(t.votes>=1)|(t.closest>.92)))|advanced
    flag=z.id.map(promote) & (z.id.map(t.strong|advanced)|z.distance.le(23)|z.g.eq(1))
    flag |= z.g.eq(1)&(z.distance.lt(18)|z.id.map(t.share).ge(.5))
    right=z.x.fillna(z.id.map(t.x)).gt(52.5)
    right=right.where(z.x.notna()|z.id.map(t.x).notna(),z.u>960)
    score=z.id.map(t.score)-z.distance.fillna(15).clip(0,50)*.035+z.g*.5
    best=score[flag].groupby([z.f,right]).idxmax()
    flag=z.index.isin(best)
    p=q.copy()
    p.loc[p.cls.eq(GK)&~flag,'cls']='player'
    p.loc[flag,'cls']=GK
    p.loc[flag,'team']=-1
    team,_=teams(p,z,t)
    p.loc[flag,'team']=team['combined'][flag]
    return p
