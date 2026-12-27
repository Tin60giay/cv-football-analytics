"""Offline role recovery from track appearance. No labels or match-specific colors."""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
import json,sys
sys.path.insert(0,'src')
from cvfootball.data import SoccerData
archive=SoccerData(Path('..'))
root=Path('outputs/round6')
bench=Path('outputs/bench5')
old=Path('outputs/ablation7')
dev=['SNGS-033','SNGS-052','SNGS-091']
hold=['SNGS-051','SNGS-032','M116']
legacy=['M'+str(i) for i in (151,157,163,170,136,139,145)]
box=['x1','y1','x2','y2']
def gt(s):
    if s.startswith('M'):
        d=archive.gt('SNMOT-'+s[1:]).copy()
        return d[d.cls.isin(['player','goalkeeper','referee'])]
    a=json.loads((Path('datasets/bench5')/s/'Labels-GameState.json').read_bytes())
    ids={i['image_id']:int(i['file_name'][:-4])-1 for i in a['images']}
    rows=[]
    for b in a['annotations']:
        if b.get('attributes',{}).get('role') not in ['player','goalkeeper','referee']:continue
        p=b['bbox_image'];x,y=p['x'],p['y']
        rows.append([ids[b['image_id']],b['track_id'],b['attributes']['role'],b['attributes']['team'],x,y,x+p['w'],y+p['h']])
    return pd.DataFrame(rows,columns=['frame','gt_id','cls','team',*box])
def pairs(a,b,thr=.5):
    a=a[:,None,:];b=b[None,:,:]
    area=lambda v:np.prod(v[:,:,2:]-v[:,:,:2],axis=-1)
    inter=np.maximum(0,np.minimum(a[:,:,2:],b[:,:,2:])-np.maximum(a[:,:,:2],b[:,:,:2])).prod(2)
    iou=inter/np.maximum(1e-8,area(a)+area(b)-inter)
    i,j=linear_sum_assignment(-iou-100*(iou>=thr))
    ok=iou[i,j]>=thr
    return i[ok],j[ok]
def load(s,tag='v8'):
    if s in legacy:
        p=pd.read_csv(old/s[1:]/f'{tag}_C.csv.gz')
        p['team']=p.offline
    else:p=pd.read_csv(bench/f'{s}_tracks.csv')
    return p.reset_index(drop=True)
def feature(s,p):
    path=root/f'{s}_feature.npy'
    if path.exists():return np.load(path)
    vec=np.full((len(p),518),np.nan,np.float32)
    groups={f:r for f,r in p.groupby('frame')}
    step=50 if s in legacy else 10
    for t in range(0,750,step):
        fn=old/s[1:]/f'{t}.npz' if s in legacy else bench/f'{s}_{t}.npz'
        with np.load(fn) as z:
            for f in range(t,t+step):
                if f not in groups:continue
                a=z['v8_'+str(f) if s in legacy else 'arr_'+str(f-t)]
                r=groups[f]
                i,j=pairs(r[box].values,a[:,:4],.25)
                vec[r.index.values[i]]=a[j,7:]
    np.save(path,vec)
    return vec
def variants(p,vec,nframes=750):
    out={'base':p.copy()}
    tid=p.track_id
    mass=p.groupby('track_id').size()
    vote=pd.crosstab(tid,p.cls).idxmax(axis=1)
    v=p.copy()
    v.cls=tid.map(vote)
    v.loc[v.cls!='player','team']=-1
    v.loc[v.cls=='player','team']=tid.map(p[p.team>=0].groupby('track_id').team.median().round()).fillna(-1)
    out['vote']=v
    # Require sustained simultaneous referee excess before relabelling either team.
    alarm=(p[p.cls=='referee'].groupby('frame').size()>=4).sum()>=.20*nframes
    for method in ['color','reid','joint','joint3','safe','kit','appearance','hybrid','margin','consensus']:
        q=p.copy()
        guarded=method in ['kit','appearance','hybrid','margin','consensus']
        if (method=='safe' or guarded) and not alarm:
            out[method]=q
            continue
        lab=pd.DataFrame(vec[:,:6]).groupby(tid).median().reindex(mass.index)
        lab=lab.fillna(lab.median()).fillna(0).values*np.array([.18,1,1,.12,.6,.6])/45
        feat=pd.DataFrame(vec[:,6:]).groupby(tid).mean().reindex(mass.index).fillna(0).values
        feat/=np.maximum(1e-6,np.linalg.norm(feat,axis=1,keepdims=True))
        X={'color':lab,'reid':feat}.get(method,np.c_[lab,feat])
        if guarded:
            chroma=lab[:,[1,2,4,5]]
            X={'appearance':feat,'hybrid':np.c_[chroma,feat*.55]}.get(method,chroma)
        k=3 if method in ['joint3','safe'] else 2
        elig=(vote.reindex(mass.index)!='goalkeeper').values
        if elig.sum()<k:
            out[method]=q
            continue
        pred=KMeans(n_clusters=k,n_init=10,random_state=42).fit_predict(X[elig],sample_weight=mass.values[elig])
        groups=pd.Series(pred,index=mass.index[elig])
        labels=tid.map(groups)
        rank=labels.value_counts().index
        if method=='safe' and (labels==rank[1]).sum()<750:
            out[method]=q
            continue
        q['team']=labels.map({rank[0]:0,rank[1]:1}).fillna(-1)
        q.loc[q.team>=0,'cls']='player'
        q.loc[(q.team<0)&labels.notna(),'cls']='referee'
        q.loc[labels.isna(),'cls']='goalkeeper'
        if guarded:
            q['cls']=p.cls
            ref=(p.cls=='referee')
            counts=labels[ref].value_counts()
            target=counts.index[0] if len(counts) else None
            recover=ref & (labels==target)
            if recover.sum()<max(.65*ref.sum(),2*nframes) or (labels==target).sum()<1:
                out[method]=p.copy()
                continue
            q.loc[recover,'cls']='player'
            if method in ['margin','consensus']:
                # Recover shaded shirts near the boundary of the two dominant kits.
                centers=[np.average(lab[groups.reindex(mass.index).eq(k).values,1:3],axis=0,
                    weights=mass.values[groups.reindex(mass.index).eq(k).values]) for k in (1-target,target)]
                delta=centers[1]-centers[0]
                score=(lab[:,1:3]-centers[0])@delta/max(delta@delta,1e-8)
                confident=tid.map(pd.Series(score,index=mass.index)).ge(.30)&labels.notna()
                q.loc[confident & ref,'cls']='player'
                q.loc[confident & ref,'team']=int(rank[1]==target)
                if method=='consensus':
                    majority=q.cls.eq('player').groupby(tid).mean()
                    active=tid.map(majority).ge(.70)&labels.notna()
                    q.loc[active,'cls']='player'
                    q.loc[active & confident,'team']=int(rank[1]==target)
                    q.loc[tid.map(majority).le(.25)&labels.notna(),'cls']='referee'
            q.loc[q.cls!='player','team']=-1
        out[method]=q
    return out
def matched(g,p):
    byframe={f:r for f,r in p.groupby('frame')}
    ix=[];jx=[]
    for f,a in g.groupby('frame'):
        if f not in byframe:continue
        b=byframe[f];i,j=pairs(a[box].values,b[box].values)
        ix.extend(a.index.values[i]);jx.extend(b.index.values[j])
    return np.array(ix,int),np.array(jx,int)
def evaluate(s,g,p,idx,method):
    i,j=idx
    a=g.loc[i];b=p.loc[j]
    r=dict(clip=s,method=method)
    for label,name in [('player','P'),('referee','R'),('goalkeeper','G')]:
        true=(a.cls.values==label)
        pred=(b.cls.values==label)
        tp=(true&pred).sum()
        r[name+'gt']=(g.cls==label).sum()
        r[name+'det']=(p.cls==label).sum()
        r[name+'tp']=tp
        r[name+'f1']=2*tp/max(1,r[name+'gt']+r[name+'det'])
    r['PtoR']=((a.cls.values=='player')&(b.cls.values=='referee')).sum()
    r['RtoP']=((a.cls.values=='referee')&(b.cls.values=='player')).sum()
    y=(a.team=='right').values.astype(int)
    valid=(a.cls.values=='player')&(b.cls.values=='player')&b.team.isin([0,1]).values
    r['team_ok']=max(((b.team.values==t)&valid).sum() for t in [y,1-y])
    r['team_recall']=r['team_ok']/max(1,r['Pgt'])
    return r
if __name__=='__main__':
    rows=[]
    for s in sys.argv[2:]:
        p=load(s);m=variants(p,feature(s,p))
        if s=='RF':
            m['consensus'].to_csv(root/f'{s}_consensus.csv',index=False)
            continue
        g=gt(s);idx=matched(g,p)
        for method,q in m.items():
            rows.append(evaluate(s,g,q,idx,method))
            if method in ['safe','vote','kit','hybrid','appearance','margin','consensus']:q.to_csv(root/f'{s}_{method}.csv',index=False)
        print(s,flush=True)
    r=pd.DataFrame(rows)
    r.to_csv(root/(sys.argv[1]+'.csv'),index=False)
    print(r[['clip','method','PtoR','RtoP','Pf1','Rf1','team_recall']].round(3).to_string(index=False))
