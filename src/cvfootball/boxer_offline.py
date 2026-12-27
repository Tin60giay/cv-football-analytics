"""Offline ball postprocessing. Input per frame = sequences of (cx,cy,confidence)."""
from math import hypot, log
import numpy as np

def trace(boxer,v8,source='Boxer',thr=.05,scale=65,gap=6,weight=.65,motion=False):
    assert len(boxer)==len(v8)
    frames=[]
    for b,v in zip(boxer,v8):
        if source=='Both':
            pts=[]
            for x,y,h in b:
                matches=[r for r in v if hypot(x-r[0],y-r[1])<=10]
                if matches:
                    u,w,q=matches[0]
                    pts.append((.55*x+.45*u,.55*y+.45*w,max(h,weight*q)+.65*min(h,weight*q)))
                else:pts.append((x,y,h))
            pts.extend((x,y,h*weight) for x,y,h in v if all(hypot(x-u,y-w)>10 for u,w,_ in b))
            frames.append(sorted(pts,key=lambda r:-r[2])[:5])
        else:frames.append((b if source=='Boxer' else v)[:5])
    path=np.full((len(frames),2),np.nan)
    if thr==0:
        for i,a in enumerate(frames):
            if a and a[0][2]>=.12:path[i]=a[0][:2]
        return path,np.zeros(len(path),bool)
    # One state per candidate plus abstention. The motion variant propagates
    # velocity on the best incoming route to each candidate.
    prev=[];scores=[0.];vel=[];back=[]
    for candidates in frames:
        now=[];idx=[];speeds=[]
        for x,y,h in candidates:
            options=[]
            for i,(u,w,_) in enumerate(prev):
                dx,dy=x-u,y-w
                distance=hypot(dx,dy)
                if motion and vel[i] is not None:
                    vx,vy=vel[i];distance=.2*distance+.8*hypot(dx-vx,dy-vy)
                options.append(scores[i]-min(4,distance/scale))
            options.append(scores[-1]-(.95 if motion else .55))
            val=max(options);j=options.index(val);idx.append(j);now.append(val+log(h/thr))
            speeds.append(None if j==len(prev) else (x-prev[j][0],y-prev[j][1]))
        options=[z-(.95 if motion else .55) for z in scores[:-1]]+[scores[-1]]
        val=max(options);idx.append(options.index(val));now.append(val)
        back.append(idx);prev=candidates;scores=now;vel=speeds
    j=scores.index(max(scores))
    for i in reversed(range(len(frames))):
        if j<len(frames[i]):path[i]=frames[i][j][:2]
        j=back[i][j]
    seen=np.isfinite(path[:,0]);ids=np.flatnonzero(seen)
    for i,j in zip(ids,ids[1:]):
        if 1<j-i<=gap+1 and np.linalg.norm(path[j]-path[i])<40*(j-i):
            path[i:j+1]=np.linspace(path[i],path[j],j-i+1)
    return path,np.isfinite(path[:,0])&~seen
