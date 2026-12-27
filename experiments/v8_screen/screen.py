"""Offline ablations on cached SoccerNet V7 detections at 1920x1080, 25 fps."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src' if (ROOT/'src').exists() else ROOT.parents[1]/'src'))
from cvfootball.pipeline import tracking_metrics
BOX=['x1','y1','x2','y2']
VAL=[151,157,163,170]
REG=[136,139,145]

def path(raw,n):
    # Last state is abstention. A path may restart after a missed detection.
    groups={int(f):a[BOX+['conf']].to_numpy(float) for f,a in raw.groupby('frame')}
    prev=np.empty((0,2))
    score=np.zeros(1)
    back=[]
    for f in range(n):
        a=groups.get(f,np.empty((0,5)))
        xy=(a[:,:2]+a[:,2:4])/2
        cost=np.zeros((len(prev)+1,len(xy)+1))
        dist=np.linalg.norm(prev[:,None]-xy[None,:],axis=2)
        cost[:-1,:-1]=np.minimum(4,dist/65)
        cost[:-1,-1]=cost[-1,:-1]=.55
        options=score[:,None]-cost
        back.append(options.argmax(0))
        score=options.max(0)+np.r_[np.log(a[:,4]/.12),0.]
        prev=xy
    out=np.full((n,4),np.nan)
    j=score.argmax()
    for f in reversed(range(n)):
        if j<len(back[f])-1:
            out[f]=groups[f][j,:4]
        j=back[f][j]
    return out

def fill(boxes,gap):
    out=boxes.copy()
    ix=np.flatnonzero(np.isfinite(boxes[:,0]))
    for i,j in zip(ix,ix[1:]):
        if 1<j-i<=gap+1 and np.linalg.norm(boxes[j,:2]-boxes[i,:2])<40*(j-i):
            out[i:j+1]=np.linspace(boxes[i],boxes[j],j-i+1)
    return out

def ball_score(b,g):
    # One prediction per frame. Keep every GT box in recall denominator.
    f=g.frame.to_numpy(int)
    x=b[f]
    y=g[BOX].to_numpy(float)
    area=lambda a: np.maximum(a[:,2:]-a[:,:2],0).prod(1)
    inter=area(np.c_[np.maximum(x[:,:2],y[:,:2]),np.minimum(x[:,2:],y[:,2:])])
    hit=inter/(area(x)+area(y)-inter)>=.5
    tp=len(np.unique(f[hit]))
    count=np.isfinite(b[:,0]).sum()
    return dict(tp=tp,pred=count,gt=len(g),precision=tp/max(count,1),recall=tp/len(g),f1=2*tp/(count+len(g)))

def bridge(p):
    adds=[]
    for _,a in p.groupby(['scene_id','track_id']):
        a=a.sort_values('frame')
        t=a.frame.to_numpy()
        boxes=a[BOX].to_numpy(float)
        for i in np.flatnonzero((np.diff(t)>1)&(np.diff(t)<=5)):
            left,right=a.iloc[i],a.iloc[i+1]
            gap=t[i+1]-t[i]
            if left.cls!=right.cls or left.team!=right.team or left.cls=='referee': continue
            if np.linalg.norm(boxes[i+1,:2]-boxes[i,:2])>gap*18: continue
            for k in range(1,gap):
                adds.append(dict(frame=t[i]+k,track_id=left.track_id,team=left.team,cls=left.cls,
                    **dict(zip(BOX,boxes[i]+(boxes[i+1]-boxes[i])*k/gap))))
    return pd.concat([p,pd.DataFrame(adds)],ignore_index=True)

def team_votes(p):
    q=p.copy()
    eligible=q.cls.eq('player') & q.team_before_refinement.isin([0,1])
    votes=q[eligible].copy()
    votes['weight']=votes.conf*votes.team_conf
    v=votes.groupby(['scene_id','track_id','team_before_refinement']).weight.sum().unstack(fill_value=0)
    reliable=v[(v.max(axis=1)>=.9*v.sum(axis=1)) & (v.sum(axis=1)>=5)]
    winners=reliable.idxmax(axis=1).to_dict()
    for key,ids in q[q.cls.eq('player')].groupby(['scene_id','track_id']).groups.items():
        if key in winners:
            q.loc[ids,'team']=winners[key]
    return q

def coverage(a,g):
    # Upper bound for a selector restricted to the original boxes, one per frame.
    c=a.merge(g,on='frame',suffixes=('','_gt'))
    x=c[BOX].to_numpy()
    y=c[[k+'_gt' for k in BOX]].to_numpy()
    area=lambda b: np.maximum(b[:,2:]-b[:,:2],0).prod(1)
    inter=area(np.c_[np.maximum(x[:,:2],y[:,:2]),np.minimum(x[:,2:],y[:,2:])])
    ok=inter/(area(x)+area(y)-inter)>=.5
    return dict(gt_boxes=len(g),frames_with_gt=g.frame.nunique(),frames_with_candidate=c.frame.nunique(),
                frames_with_match=c.frame[ok].nunique(),max_raw_recall=c.frame[ok].nunique()/len(g))

def run():
    results=[]; bounds=[]
    data=ROOT/'cache'
    for num in VAL+REG:
        seq='SNMOT-'+str(num)
        split='val' if num in VAL else 'regression'
        read=lambda tag:pd.read_csv(data/(seq+'_'+tag+'.csv'))
        gt=read('gt')
        a=read('raw')
        p=read('people')
        old=read('ball_trajectory').set_index('frame')
        n=750
        assert old.index.is_unique and len(old)==n and old.scene_id.nunique()==1
        a=a[a.cls=='ball']
        best=a.sort_values('conf',ascending=False).drop_duplicates('frame').set_index('frame')
        b=path(a,n)
        bounds.append(dict(seq=seq,**coverage(a,gt[gt.cls=="ball"])))
        def save(task,method,metrics):
            results.append(dict(split=split,seq=seq,task=task,method=method,**metrics))
        for name,x in [('V7',old),('top1',best[best.conf>=.15]),('observed',old[old.source=='observed'])]:
            save('ball',name,ball_score(x.reindex(range(n))[BOX].to_numpy(),gt[gt.cls=='ball']))
        for gap in (0,3,6):
            save('ball','path'+str(gap),ball_score(fill(b,gap),gt[gt.cls=='ball']))
        for name,q in [('V7',p),('bridge4',bridge(p)),('vote90',team_votes(p))]:
            assert not q.duplicated(['frame','track_id']).any()
            save('people',name,tracking_metrics(q,gt,n))
        print(seq,flush=True)
    pd.DataFrame(bounds).to_csv(ROOT/'coverage.csv',index=False)
    r=pd.DataFrame(results)
    r.to_csv(ROOT/'clips.csv',index=False)
    summary=r.groupby(['task','split','method']).mean(numeric_only=True)
    for key in ['tp','gt','pred','num_switches','num_false_positives','num_misses','num_fragmentations']:
        summary[key]=r.groupby(['task','split','method'])[key].sum(min_count=1)
    summary.to_csv(ROOT/'summary.csv')
    print(summary[['precision','recall','f1','idf1','num_switches','num_fragmentations']].round(4).to_string())
if __name__=='__main__':
    run()
