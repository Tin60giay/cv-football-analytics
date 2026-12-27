"""Offline, cached coordinates only. Bits A,V,K,C,I,R,B."""
from pathlib import Path
import sys,json,io,zipfile,itertools
import numpy as np,pandas as pd
from math import hypot
out=Path(__file__).resolve().parent;root=out.parents[1]
sys.path.insert(0,str(root/'src/cvfootball'))
from boxer_offline import trace
N=750;val=[151,157,163,170];test=[136,139,145];bits='AVKCIRB'
z=zipfile.ZipFile(root/'colab_upload/V8/soccer_v8.zip')
def load(k):
 d={s:[[] for i in range(N)] for s in val+test}
 for s,f,x,y,u,w,h in json.loads((root/f'outputs/ball_review/full19/{k}.json').read_text()):
    d[s][f].append(((x+u)/2,(y+w)/2,h))
 for a in d.values():
    for t in a:t.sort(key=lambda r:-r[2])
 return d
box=load('Boxer');v8=load('V8')
def apply(a,p):return np.einsum('nij,nj->ni',a[:,:2,:2],p)+a[:,:2,2]
def candidates(s):
 # Stabilize XY by cumulative inverse affine motion.
 g=np.load(root/f'outputs/ablation7/gmc{s}.npy');T=np.repeat(np.eye(3)[None],N,axis=0)
 for f in range(1,N):T[f,:2]=g[f]@T[f-1]
 U=np.linalg.inv(T)
 people=pd.read_csv(root/f'outputs/ablation7/chosen_tracks/SNMOT-{s}_v8.csv.gz')
 feet={f:np.c_[(r.x1+r.x2)/2,r.y2,r.y2-r.y1] for f,r in people[people.cls!='referee'].groupby('frame')}
 data=[];quality=[]
 for f,(b,v) in enumerate(zip(box[s],v8[s])):
    a=[]
    for x,y,h in b:
        m=[r for r in v if hypot(x-r[0],y-r[1])<=10]
        if m:
            u,w,q=m[0];a.append((.55*x+.45*u,.55*y+.45*w,max(h,.5*q)+.65*min(h,.5*q),2))
        else:a.append((x,y,h,1))
    a.extend((x,y,h*.5,0) for x,y,h in v if all(hypot(x-u,y-w)>10 for u,w,_ in b))
    a.sort(key=lambda r:-r[2]);a=a[:10]
    data.append([(x,y,h,k,*list(U[f,:2]@[x,y,1])) for x,y,h,k in a])
    quality.append([bool(b and b[0][2]>=.12),bool(v and v[0][2]>=.12),any(r[3]==2 and r[2]>.12 for r in a)])
 q=pd.DataFrame(quality,dtype=float).rolling(25,min_periods=1,center=True).mean().values
 for f,a in enumerate(data):
    for j,(x,y,h,k,u,w) in enumerate(a):
        dist=lambda r:hypot(r[4]-u,r[5]-w)
        before,after=([r for r in data[t][:5] if r[2]>.035] if 0<=t<N else [] for t in [f-1,f+1])
        near=[min(map(dist,arr),default=999) for arr in [before,after]]
        # Reliability of each detector in the local time window, and consensus.
        A=(1.5 if k==2 else (.45 if k==0 and q[f,0]>.5 else .8 if k==0 else 1.1))
        R=.35 if min(near)>45 else 1.
        if before and after:
            e=min(hypot(l[4]+r[4]-2*u,l[5]+r[5]-2*w) for l in before for r in after if dist(l)<60 and dist(r)<60) if max(near)<60 else 999
            if e<12:R=1.4
        # Discount persistent stationary alternatives far from players, favor local play when ambiguous.
        p=feet.get(f,np.empty((0,3)));d=(np.hypot(p[:,0]-x,p[:,1]-y)/np.maximum(p[:,2],15)).min(initial=999)
        still=sum(any(dist(r)<6 for r in data[t][:5]) for t in range(max(0,f-12),min(N,f+13),3))
        B=.18 if still>=6 and d>1.3 else (1.4 if d<.6 and len(a)>1 else 1.)
        a[j]+= (A,R,B)
 return data,T,U
def smooth(x):
 # Isotropic constant velocity Kalman filter, independent axes with shared covariance.
 y=x.copy();F=np.array([[1.,1.],[0.,1.]]);Q=3*np.array([[.25,.5],[.5,1.]])
 idx=np.where(np.isfinite(x[:,0]))[0]
 for segment in np.split(idx,np.where((np.diff(idx)>1)|(np.linalg.norm(np.diff(x[idx],axis=0),axis=1)>65))[0]+1):
    if len(segment)<3:continue
    m=np.stack([x[segment[0]],np.zeros(2)]);P=np.diag([5.,400.]);states=[m];gains=[]
    for t in segment[1:]:
        pred=F@P@F.T+Q;gains.append(P@F.T@np.linalg.inv(pred));K=pred[:,0]/(pred[0,0]+5)
        m=F@m;m=m+K[:,None]*(x[t]-m[0]);P=pred-K[:,None]*pred[0];states.append(m)
    for j in reversed(range(len(gains))):
        m=states[j]+gains[j]@(m-F@states[j]);y[segment[j]]=m[0]
 return y
def fill(x,adaptive):
 y=x.copy();ids=np.flatnonzero(np.isfinite(x[:,0]))
 for i,j in zip(ids,ids[1:]):
    n=j-i
    if not 1<n<=11:continue
    v=(x[j]-x[i])/n
    if np.linalg.norm(v)>=40:continue
    if adaptive:
        speeds=[]
        if i>0 and np.isfinite(x[i-1,0]):speeds.append(x[i]-x[i-1])
        if j<N-1 and np.isfinite(x[j+1,0]):speeds.append(x[j+1]-x[j])
        if n>4 and (not speeds or min(np.linalg.norm(w-v) for w in speeds)>9):continue
        if n>7 and len(speeds)<2:continue
        if len(speeds)==2 and max(np.linalg.norm(w-v) for w in speeds)<8:
            t=np.arange(1,n)[:,None]/n
            y[i+1:j]=x[i]+t*n*v+n*t*(1-t)*((1-t)*(speeds[0]-v)-t*(speeds[1]-v));continue
    y[i+1:j]=np.linspace(x[i],x[j],n+1)[1:-1]
 return y
def study(s):
 a,T,U=candidates(s);g=pd.read_csv(io.BytesIO(z.read(f'gt/SNMOT-{s}.csv'))).query("cls=='ball'")
 f=g.frame.to_numpy(int);gt=np.c_[g.x+g.w/2,g.y+g.h/2];tracks={};rows=[]
 for A,R,B,C in itertools.product([0,1],repeat=4):
    seq=[sorted([(u if C else x,w if C else y,h*(alpha if A else 1)*(rho if R else 1)*(beta if B else 1)) for x,y,h,k,u,w,alpha,rho,beta in frame],key=lambda r:-r[2]) for frame in a]
    raw=trace(seq,seq,thr=.05,scale=22,gap=0,motion=True)[0]
    for V in [0,1]:
        p=raw.copy()
        if V:
            q=p if C else apply(U,p);d=np.linalg.norm(np.diff(q,axis=0),axis=1)
            bad=~(d<=45);single=np.r_[True,bad]&np.r_[bad,True]
            p[single]=np.nan
        for K in [0,1]:
            point=smooth(p) if K else p
            for I in [0,1]:
                code=''.join(c for c,b in zip(bits,[A,V,K,C,I,R,B]) if b) or 'base'
                path=fill(point,I)
                if C:path=apply(T,path)
                seen=np.isfinite(path[:,0]);interp=seen&~np.isfinite(p[:,0])
                tracks[code]=np.c_[path,interp]
                if code=='base':
                    old=pd.read_csv(root/f'outputs/boxer20/{s}_Both new.csv')[['x','y']].values
                    np.testing.assert_allclose(path,old,equal_nan=True,atol=1e-6)
                hit=np.unique(f[np.linalg.norm(gt-path[f],axis=1)<=8])
                rows.append(dict(clip=s,code=code,gt=len(f),pred=seen.sum(),hit=len(hit),filled=interp.sum(),goodfill=interp[hit].sum(),absent=seen[~np.isin(np.arange(N),f)].sum()))
 np.savez_compressed(out/f'{s}.npz',**tracks);print(s,len(rows),flush=True);return rows
def group(d):
 t=d.drop(columns='clip').groupby('code').sum(numeric_only=True);t['F1']=200*t.hit/(t.pred+t['gt']);return t
d=pd.DataFrame([r for s in val for r in study(s)])
v=group(d);winner=sorted(v.index,key=lambda k:(-v.loc[k,'F1'],len(k),k))[0]
(out/'winner.txt').write_text(winner);print('LOCK',winner,flush=True)
e=pd.DataFrame([r for s in test for r in study(s)])
allrows=pd.concat([d,e]);allrows.to_csv(out/'clips.csv',index=False)
t=group(allrows);t['game9']=v.F1;t['game8']=group(e).F1
t=t.sort_values('game9',ascending=False);t.to_csv(out/'scores.csv')
print(t.loc[['base',winner,bits,*bits]].round(3))
for s in val+test:
 path=np.load(out/f'{s}.npz')[winner]
 pd.DataFrame(path,columns=['x','y','interpolated']).to_csv(out/f'{s}_selected.csv',index_label='frame')


