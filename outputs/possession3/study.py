from pathlib import Path
import sys,itertools,json
import numpy as np,pandas as pd
from labels import labels
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p.parent/'possession'))
from estimate import tracks,clips,out
N=750
# Fixed goalkeeper kit calibration by match from key.jpg. Only verified tracks.
kits={151:{18:0,113:1},157:{6:0},163:{142:0,202:1},170:{4:0,24:1,55:1},136:{31:0,39:0},139:{100:1,101:1},145:{7:1,60:1}}
def setup(s):
 global base,vel,speed,acc,cand,xy,interp,stabilized
 base=pd.read_csv(out/f'{s}.csv')
 b=np.load(p.parent/f'round2/{s}.npz')['KI'];xy=b[:,:2];interp=b[:,2]
 g=np.load(p.parent/f'ablation7/gmc{s}.npy')
 t=np.repeat(np.eye(3)[None],N,axis=0)
 for f in range(1,N):t[f,:2]=g[f]@t[f-1]
 stabilized=np.einsum('nij,nj->ni',np.linalg.inv(t),np.c_[xy,np.ones(N)])[:,:2]
 v=xy[1:]-np.einsum('ijk,ik->ij',g[1:],np.c_[xy[:-1],np.ones(N-1)])
 vel=np.linalg.norm(v,axis=1)
 speed=pd.Series(np.r_[vel,np.nan]).rolling(3,center=True,min_periods=1).median().values
 acc=np.r_[0,np.linalg.norm(np.diff(v,axis=0),axis=1),0]
 cand=[[] for _ in range(N)]
 for f,people in tracks(s).items():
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
def direct(s,m):
 state=np.where(np.isfinite(xy[:,0]),'free','lost').astype(object)
 team=np.full(N,-1);holder=np.full(N,-1);votes=[None]*N
 for f,c in enumerate(cand):
  if not c:continue
  def side(r):return kits[s].get(r[1],r[2]) if m&64 and r[3]=='goalkeeper' else r[2]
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
def metrics(y,r):
 keep=y!='?';y=y[keep];r=r[keep]
 result={}
 for k in 'ABC':
  tp=sum((y==k)&(r==k));result[k]=200*tp/max(1,sum(y==k)+sum(r==k))
 result['macro']=np.mean(list(result.values()))
 result['dead_fp']=sum((y=='D')&(r!='U'))
 result['wrong_team']=sum(((y=='A')&(r=='B'))|((y=='B')&(r=='A')))
 result['matched']=sum(y==r);result['n']=len(y);return result
def name(m):return '+'.join('P'+str(i+1) for i in range(7) if m>>i&1) or 'V1'
def run():
 rows=[];results={};truth={};pred={}
 for s in clips:
  setup(s);truth[s]=np.array(list(labels[s]));step=15 if s>=151 else 25
  cache={}
  for m in range(128):
   key=m&86
   if key not in cache:cache[key]=direct(s,m)
   team,h,state=infer(cache[key],m)
   if m==0:
    assert np.array_equal(team,base.team) and np.array_equal(h,base.holder.fillna(-1)) and np.array_equal(state,base.state),s
   results[s,m]=(team,h,state)
   r=np.where(team==0,'A',np.where(team==1,'B',np.where(state=='duel','C','U')))
   pred[s,m]=r[::step]
   rows.append(dict(clip=s,mask=m,config=name(m),coverage=100*np.mean(team>=0),contest=sum(r=='C'),**metrics(truth[s],pred[s,m])))
  print('done',s,flush=True)
 table=pd.DataFrame(rows);table.to_csv(p/'clips.csv',index=False)
 def score(ss):
  return pd.DataFrame([dict(mask=m,config=name(m),size=m.bit_count(),**metrics(np.concatenate([truth[s] for s in ss]),np.concatenate([pred[s,m] for s in ss]))) for m in range(128)]).sort_values(['macro','dead_fp','wrong_team','size','mask'],ascending=[False,True,True,True,True])
 val=score(clips[:4]);win=int(val.iloc[0]['mask']);val.to_csv(p/'game9.csv',index=False)
 (p/'winner.txt').write_text(str(win));test=score(clips[4:]);test.to_csv(p/'game8.csv',index=False)
 print(val.head(6).to_string(index=False));print(test[test['mask'].isin([0,win,127])].to_string(index=False))
 audit=[]
 for s in clips:
  setup(s);team,h,state=results[s,win];d=base.iloc[:,:5].copy()
  d['state']=state;d['holder']=pd.Series(h).mask(h<0).astype('Int64');d['team']=team
  for k in (0,1):d[f't{k}']=np.cumsum(team==k)
  d['contest']=np.cumsum(state=='duel');d.to_csv(p/f'{s}.csv',index=False)
  for i,y in enumerate(truth[s]):audit.append([s,i*(15 if s>=151 else 25),y,pred[s,0][i],pred[s,win][i]])
 pd.DataFrame(audit,columns=['clip','frame','ref','V1','V2']).to_csv(p/'audit.csv',index=False)
 print(table[table['mask'].isin([0,win])].round(2).to_string(index=False))
if __name__=='__main__':run()
