"""Offline heuristic using cached KI and C+V tracks only. No annotations."""
from pathlib import Path
import numpy as np,pandas as pd
from collections import Counter
out=Path(__file__).resolve().parent
clips=[151,157,163,170,136,139,145]
def tracks(s):
 d=pd.read_csv(out.parent/f'ablation7/chosen_tracks/SNMOT-{s}_v8.csv.gz')
 assert set(d.config)=={'C+V'}
 return {f:list(g.itertuples()) for f,g in d.groupby('frame')}
def estimate(s):
 t=tracks(s);ball=np.load(out.parent/f'round2/{s}.npz')['KI']
 gmc=np.load(out.parent/f'ablation7/gmc{s}.npy')
 vel=np.linalg.norm(ball[1:,:2]-np.einsum('ijk,ik->ij',gmc[1:],np.c_[ball[:-1,:2],np.ones(len(ball)-1)]),axis=1)
 speed=pd.Series(np.r_[vel,np.nan]).rolling(3,center=True,min_periods=1).median().values
 votes=[];data=[]
 for f,(x,y,interp) in enumerate(ball):
    candidates=[];state='lost' if not np.isfinite(x) else 'free'
    if state!='lost':
     for a in t.get(f,[]):
        if a.cls not in ['player','goalkeeper']:continue
        h=max(a.y2-a.y1,25);w=a.x2-a.x1
        dx=max(0,abs(x-(a.x1+a.x2)/2)-min(.32*w,.15*h))
        dy=abs(y-a.y2+.045*h)
        if a.cls=='goalkeeper' and a.x1<=x<=a.x2 and a.y1+.22*h<=y<=a.y2:dy=min(dy,.13*h)
        dist=np.hypot(dx,dy*1.35)/h
        if dist<(.43 if interp else .53):candidates.append((dist,int(a.track_id),int(a.team),a.cls,h))
    candidates.sort();vote=None
    if candidates:
        d,i,team,cls,h=candidates[0]
        if speed[f]>.24*h and d>.13:state='fast'
        elif any(q[2]!=team and q[0]-d<.12 for q in candidates[1:]):state='duel'
        else:vote=(i,team,cls);state='brief'
    votes.append(vote);data.append([f,f/25,x,y,int(interp),state,None,-1])
 for f,v in enumerate(votes):
    if not v:continue
    # Keep short touches only with support from nearby frames.
    if votes[max(0,f-3):f+4].count(v)<3:continue
    data[f][5:]=['control' if v[1]>=0 else 'unassigned',v[0],v[1]]
 df=pd.DataFrame(data,columns='frame seconds ball_x ball_y interpolated state holder team'.split())
 df['holder']=df.holder.astype('Int64')
 # Bridge only supported same-team transitions, never fabricate a player ID.
 df['direct_team']=df.team
 ids=np.flatnonzero(df.team.values>=0)
 for i,j in zip(ids,ids[1:]):
    if not 1<j-i<=51 or df.team.iat[i]!=df.team.iat[j]:continue
    q=df.iloc[i+1:j]
    if q.state.isin(['duel','unassigned','lost']).any() or any(v and v[1]!=df.team.iat[i] for v in votes[i+1:j]):continue
    if np.any(~np.isfinite(vel[i:j])) or vel[i:j].max()>60:continue
    same=df.holder.iat[i]==df.holder.iat[j]
    if same and j-i>16:continue
    df.loc[i+1:j-1,'team']=df.team.iat[i]
    df.loc[i+1:j-1,'state']='carry' if same else 'pass'
 for k in [0,1]:df[f't{k}']=(df.team==k).cumsum()
 n=df.t0+df.t1;df['a_pct']=100*df.t0/n.replace(0,np.nan);df['b_pct']=100-df.a_pct
 df['coverage']=100*n/(df.frame+1)
 assert (df.holder.notna()==df.state.isin(['control','unassigned'])).all()
 return df
if __name__=='__main__':
 rows=[]
 for s in clips:
    d=estimate(s);d.to_csv(out/f'{s}.csv',index=False,float_format='%.4f')
    a=d.iloc[-1];print(s,d.state.value_counts().to_dict(),a.t0,a.t1)
    rows.append(dict(clip=s,game=9 if s>=151 else 8,A_sec=a.t0/25,B_sec=a.t1/25,unknown_sec=(750-a.t0-a.t1)/25,A_pct=a.a_pct,B_pct=a.b_pct,coverage=a.coverage))
 pd.DataFrame(rows).to_csv(out/'summary.csv',index=False,float_format='%.2f')
