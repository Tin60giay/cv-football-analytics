"""Offline possession with automatic goalkeeper teams and stoppage flags."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import core
from functools import lru_cache

dest=Path('outputs/possession_v3')
clips=[151,157,163,170,136,139,145]
def people(s):
    d=pd.read_csv(f'outputs/round7/M{s}_segments.csv')
    assert d.team.isin([-1,0,1]).all()
    d['team']=d.team.astype(int)
    return {f:list(g.itertuples()) for f,g in d.groupby('frame')}

@lru_cache(None)
def balls():
    result={}
    for model in ['V8','Boxer']:
        for s,f,x,y,u,v,c in json.loads(Path(f'outputs/ball_review/full19/{model}.json').read_text()):
            if c>=.12:result.setdefault((s,f),[]).append(((x+u)/2,(y+v)/2,c,model))
    return result

def rolling(a,k,stat='mean'):
    return getattr(pd.Series(a).rolling(k,center=True,min_periods=1),stat)().to_numpy()

def sustained(a,n):
    result=np.zeros(len(a),bool)
    for i,j in core.runs(a):
        if a[i] and j-i>=n:result[i:j]=True
    return result

def signals(s):
    H=np.load(f'outputs/tactics4/{s}_H.npy')
    coords=core.xy
    v=np.einsum('nij,nj->ni',H,np.c_[coords/2,np.ones(core.N)])
    with np.errstate(divide='ignore',invalid='ignore'):
        x,y=(v[:,:2]/v[:,2:]).T
    edge=np.minimum.reduce([x,105-x,y,68-y])
    # Avoid treating the ground projection of a high ball as an exit.
    near=rolling((edge<2.5)&(edge>-12),15)>.50
    pace=rolling(core.speed,13,'median')
    still=sustained((pace<1.1)&np.isfinite(coords[:,0]),28)
    setpiece=still & ((np.hypot(x-52.5,y-34)<3.0)|(np.minimum(x,105-x)<7)|near)
    restart=np.zeros(core.N,bool)
    for i,j in core.runs(still):
        if still[i] and (i<12 or setpiece[i:j].mean()>.30):
            restart[max(0,i-6):j]=True
    outside=sustained((rolling((edge<-.6)&(edge>-15),17)>.52)&(pace<15),10)
    # Once across a boundary, require sustained movement back on the pitch.
    exit_flag=outside.copy()
    resumed=rolling((edge>1.0)&(core.speed>2.5),13)>.6
    for i,j in core.runs(outside):
        if outside[i]:
            k=j
            while k<min(core.N,j+75) and not resumed[k]:k+=1
            exit_flag[max(i-4,0):k]=True
    # Reject duplicate boxes close to the same centre. Require a second
    # detector or a high score and temporal support away from KI.
    alt=np.zeros(core.N,bool)
    for f,(u,w) in enumerate(coords):
        if not np.isfinite(u):continue
        a=balls().get((s,f),[])
        for X,Y,c,m in a:
            if np.hypot(X-u,Y-w)<70:continue
            if c>=.38 or any(k!=m and np.hypot(px-X,py-Y)<12 for px,py,_,k in a):
                alt[f]=True
                break
    multi=sustained(rolling(alt,21)>=.38,8)
    ambiguous=rolling(multi,31,'max').astype(bool)
    return pd.DataFrame(dict(ball_pitch_x=x,ball_pitch_y=y,pace=pace,stationary=still,
                             restart=restart,outside=outside,exit_flag=exit_flag,
                             multi=multi,ambiguous=ambiguous))

def prepare(s):
    core.setup(s,people(s))
    return signals(s),core.direct(62)

def predict(flags,raw,mask):
    # Bit 1 set pieces, 2 sustained exit, 4 stronger persistence, 8 & 16 multiple candidates.
    why=np.full(core.N,'',object)
    if mask&8:why[flags.ambiguous if mask&16 else flags.multi]='multiple'
    if mask&2:why[flags.exit_flag if mask&4 else flags.outside]='boundary'
    if mask&1:why[flags.restart]='restart'
    stop=why!=''
    team,h,state,votes=[v.copy() for v in raw]
    team[stop]=-1;h[stop]=-1;state[stop]='lost'
    for i in np.flatnonzero(stop):votes[i]=None
    t,h,state=core.infer((team,h,state,votes),62)
    state[stop]=why[stop];t[stop]=-1;h[stop]=-1
    d=pd.DataFrame(dict(frame=np.arange(core.N),seconds=np.arange(core.N)/25,
                        ball_x=core.xy[:,0],ball_y=core.xy[:,1],interpolated=core.interp,
                        state=state,holder=pd.Series(h).mask(h<0).astype('Int64'),team=t,
                        t0=np.cumsum(t==0),t1=np.cumsum(t==1),contest=np.cumsum(state=='duel')))
    return pd.concat([d,flags],axis=1)
