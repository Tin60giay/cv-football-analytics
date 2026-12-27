"""V2 touch and smoothing logic with supplied people, no manual overrides."""
from pathlib import Path
import numpy as np,pandas as pd
N=750
def setup(s,people):
 global vel,speed,acc,cand,xy,interp,stabilized
 b=np.load(Path("outputs")/f'round2/{s}.npz')['KI'];xy=b[:,:2];interp=b[:,2]
 g=np.load(Path("outputs")/f'ablation7/gmc{s}.npy')
 t=np.repeat(np.eye(3)[None],N,axis=0)
 for f in range(1,N):t[f,:2]=g[f]@t[f-1]
 stabilized=np.einsum('nij,nj->ni',np.linalg.inv(t),np.c_[xy,np.ones(N)])[:,:2]
 v=xy[1:]-np.einsum('ijk,ik->ij',g[1:],np.c_[xy[:-1],np.ones(N-1)])
 vel=np.linalg.norm(v,axis=1)
 speed=pd.Series(np.r_[vel,np.nan]).rolling(3,center=True,min_periods=1).median().values
 acc=np.r_[0,np.linalg.norm(np.diff(v,axis=0),axis=1),0]
 cand=[[] for _ in range(N)]
 for f,people in people.items():
  x,y=xy[f]
  for a in people:
   if a.cls not in ('player','goalkeeper'):continue
   h=max(a.y2-a.y1,25);w=a.x2-a.x1
   dx=max(0,abs(x-(a.x1+a.x2)/2)-min(.32*w,.15*h))
   dy=abs(y-a.y2+.045*h)
   if a.cls=='goalkeeper' and a.x1<=x<=a.x2 and a.y1+.22*h<=y<=a.y2:dy=min(dy,.13*h)
   d=np.hypot(dx,dy*1.35)/h
   if d<1.45:cand[f].append((d,int(a.track_id),int(a.team),a.cls,h))
  cand[f].sort()
def direct(m):
 state=np.where(np.isfinite(xy[:,0]),'free','lost').astype(object)
 team=np.full(N,-1);holder=np.full(N,-1);votes=[None]*N
 for f,c in enumerate(cand):
  if not c:continue
  def side(r):return r[2]
  def radius(r):
   return (.43 if interp[f] else .53)+(np.clip(.33-speed[f]/r[4],-.08,.31) if m&2 else 0)
  valid=[r for r in c if r[0]<radius(r)]
  if m&16:
   a,b=[min([r[0] for r in c if side(r)==k],default=9) for k in (0,1)]
   if max(a,b)<1.15 and abs(a-b)<.32 and min(a,b)>.08:
    state[f]='duel';continue
  if not valid:continue
  d,i,_,cls,h=valid[0];k=side(valid[0])
  fast=speed[f]>.24*h and d>.13
  if m&4:
   fast=(speed[f]>.17*h and d>.11 and acc[f]<.09*h) or (acc[f]>.25*h and d>.33)
  if fast:state[f]='fast'
  elif any(side(q)!=k and q[0]-d<.12 for q in valid[1:]):state[f]='duel'
  else:votes[f]=(i,k,cls);state[f]='brief'
 for f,v in enumerate(votes):
  if v and votes[max(0,f-3):f+4].count(v)>=3:
   holder[f],team[f],_=v;state[f]='control' if team[f]>=0 else 'unassigned'
 return team,holder,state,votes
def runs(t):
 idx=np.r_[0,np.where(t[1:]!=t[:-1])[0]+1,N]
 return zip(idx[:-1],idx[1:])
def smooth(team,state):
 # states A B contest unknown. Viterbi min-cost decoding.
 obs=np.where(team>=0,team,np.where(state=='duel',2,3))
 cost=np.array([[0,5,2,1.6],[5,0,2,1.6],[1.8,1.8,0,1],[.48,.48,.62,0]])[obs]
 cost[np.isin(state,['lost','unassigned']),:3]=20
 trans=np.array([[0,8,3,4],[8,0,3,4],[3,3,0,2],[4,4,2,0]])
 prev=cost[0];back=np.zeros((N,4),int)
 for f in range(1,N):
  z=prev[:,None]+trans;back[f]=z.argmin(0);prev=z.min(0)+cost[f]
 path=np.zeros(N,int);path[-1]=prev.argmin()
 for f in range(N-1,0,-1):path[f-1]=back[f,path[f]]
 return path,obs
def infer(raw,m):
 team,holder,state,votes=[x.copy() for x in raw]
 if m&1:
  last=-1;end=-99
  for i,j in runs(team.copy()):
   if team[i]<0:continue
   if last>=0 and last!=team[i] and i-end<12 and j-i<5:
    team[i:j]=-1;holder[i:j]=-1;state[i:j]='brief';votes[i:j]=[None]*(j-i)
   else:last=team[i];end=j
 ids=np.flatnonzero(team>=0)
 for i,j in zip(ids,ids[1:]):
  if not 1<j-i<=(91 if m&8 else 51):continue
  q=slice(i+1,j)
  if any(x in ('lost','unassigned') for x in state[q]):continue
  if team[i]!=team[j]:
   if m&16 and j-i<=24 and 'duel' in state[q]:state[q]='duel'
   continue
  if 'duel' in state[q] or any(v and v[1]!=team[i] for v in votes[q]):continue
  same=holder[i]==holder[j]
  ok=j-i<=(16 if same else 51) and np.max(vel[i:j])<=60
  if m&8 and not ok:
   length=np.sum(vel[i:j]);disp=np.linalg.norm(stabilized[j]-stabilized[i])
   ok=j-i<=(35 if same else 91) and np.max(vel[i:j])<96 and (disp>.52*length or (same and length<180))
  if ok:team[q]=team[i];state[q]='carry' if same else 'pass'
 if m&32:
  path,obs=smooth(team,state);change=path!=obs
  holder[change]=-1;team[change]=np.where(path[change]<2,path[change],-1)
  state[change]=np.array(['smooth','smooth','duel','brief'])[path[change]]
 return team,holder,state
