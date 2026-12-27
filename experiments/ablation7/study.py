"""Run from project_GPT. Reuses exactly the same detections and camera motion per clip."""
import os,sys,contextlib,io,time
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
sys.path[:0]=['src','outputs/three_models']
from full_people import (Path,cv2,np,pd,torch,SimpleNamespace,d,BOX,NAMES,Deep_EIoU,TeamEstimator,aggregate_teams,team_votes,link,gta,iou,linear_sum_assignment,yaml)
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.engine.results import Boxes
from cvfootball.pipeline import mot_iou_matrix
import motmetrics as mm
torch.set_num_threads(1)
cv2.setNumThreads(1)
root=Path('outputs/ablation7')
# Mean pairwise cosine distance is one minus the dot of mean unit vectors.
def distance(i,j,a,b):
    if i!=j and not set(a.times).isdisjoint(b.times):return 1.
    def mean(t):
        if getattr(t,'_n',0)!=len(t.features):
            v=np.asarray(t.features,dtype=np.float64)
            t._unitmean=(v/np.linalg.norm(v,axis=1,keepdims=True).clip(1e-12)).mean(0)
            t._n=len(v)
        return t._unitmean
    return 1.-mean(a)@mean(b)
gta.get_distance=distance
def read(folder,k):
    data=[]
    for i in range(0,750,50):
        with np.load(folder/f'{i}.npz') as z:
            data.extend(z[k+'_'+str(f)] for f in range(i,i+50))
    return data

def track(data,warps,method):
    bot=method in 'AB'
    reid=method in 'BE'
    cfg=yaml.safe_load(Path('configs/botsort_local.yaml').read_text())
    cfg.update(with_reid=reid,occ_iou_thresh=.5,occ_sim_thresh=.7,occ_buffer_frames=24)
    if bot:
        tr=BOTSORT(SimpleNamespace(**cfg))
        if reid:tr.encoder=lambda vec,xywh:vec.copy()
    else:
        cfg['appearance_thresh']=.25
        tr=Deep_EIoU(SimpleNamespace(**cfg),frame_rate=25)
        if not reid:
            # These upstream hooks require appearance vectors even when with_reid=False.
            tr.detect_occlusions=lambda:None
            tr.collect_candidate_features=lambda *args:None
            tr.delayed_match_occluded_tracks=lambda:None
    rows=[];feats=[];emb={}
    for f,a in enumerate(data):
        vec=a[:,13:]
        assert vec.shape[1]==512
        if bot:
            tr.gmc.apply=lambda *args:warps[f]
            x=a[:,:6].copy();x[:,5]=0
            hits=tr.update(Boxes(x,(1080,1920)).numpy(),np.empty(1),feats=vec if reid else None)
            pairs=[(int(h[4]),int(h[-1]),h[:4]) for h in hits]
        else:
            hits=tr.update(a[:,:5].astype(float),vec.copy() if reid else None)
            pairs=[]
            if hits and len(a):
                m=iou([h.last_tlbr for h in hits],a[:,:4])
                for i,j in zip(*linear_sum_assignment(-m)):
                    if m[i,j]>=.95:pairs.append((int(hits[i].track_id),j,hits[i].last_tlbr))
        for tid,j,b in pairs:
            det=a[j]
            emb[tid,f]=vec[j]
            feats.append(det[7:13] if np.isfinite(det[7:13]).all() else None)
            rows.append((f,tid,NAMES[int(det[5])],float(det[4]),0,int(det[6]),*b))
    p=pd.DataFrame(rows,columns=['frame','track_id','cls','conf','scene_id','pitch']+BOX)
    assert not p.duplicated(['frame','track_id']).any()
    return p,feats,emb

def teams(p,feats):
    ids=[i for i,x in enumerate(feats) if x is not None]
    team=TeamEstimator([feats[i] for i in ids if p.frame.iat[i]%5==0 and p.cls.iat[i]=='player'],42)
    p[['team','team_conf']]=[team.predict(x,int(tid),c) if k=='player' else (-1,0.) for x,tid,c,k in zip(feats,p.track_id,p.conf,p.cls)]
    return ids
def evaluate(pred,gt):
    acc=mm.MOTAccumulator(auto_id=True)
    pp=pred[pred.cls!='referee']
    p=pp[['track_id',*BOX,'team','offline']].to_numpy(float)
    pl=pp.cls.to_numpy()=='player'
    cuts=np.searchsorted(pp.frame.to_numpy(),np.arange(751))
    votes=[]
    for f in range(750):
        idx=slice(cuts[f],cuts[f+1]);a=p[idx];b,bpl=gt[f]
        xy=a[:,1:5].copy();xy[:,2:]-=xy[:,:2]
        dist=mot_iou_matrix(b[:,1:5],xy,max_iou=.5)
        acc.update(b[:,0].astype(int),a[:,0].astype(int),dist)
        aa=a[pl[idx]];bb=b[bpl]
        if not len(aa) or not len(bb):continue
        ov=iou(aa[:,1:5],bb[:,5:9])
        r,c=linear_sum_assignment(np.where(ov>=.5,-100-ov,0))
        ok=ov[r,c]>=.5
        votes.append(np.c_[aa[r[ok],5:7],bb[c[ok],9]])
    metrics=['idf1','mota','num_switches','num_fragmentations','precision','recall','num_false_positives','num_misses']
    result=mm.metrics.create().compute(acc,metrics=metrics,name='all').iloc[0].to_dict()
    pairs=np.vstack(votes)
    for i in [0,1]:
        v=pairs[:,i];y=pairs[:,2]
        yield dict(**result,team_acc=max((v==y).mean(),(v==1-y).mean()),coverage=(v>=0).mean(),matched=len(v))
def truth(n):
    g=d.gt(f'SNMOT-{n}')
    g=g[g.cls.isin(['player','goalkeeper'])].sort_values('frame',kind='stable').copy()
    g['side']=g.team.map({'left':0,'right':1}).fillna(-5)
    garray=g[['gt_id','x','y','w','h',*BOX,'side']].to_numpy(float)
    ix=np.searchsorted(g.frame.values,np.arange(751))
    pl=g.cls.values=='player'
    return [(garray[a:b],pl[a:b]) for a,b in zip(ix,ix[1:])]
def run(n,tag):
    folder=root/str(n);dest=folder/(tag+'_scores.csv')
    if dest.exists():return
    started=time.time()
    data=read(folder,tag)
    gt=truth(n)
    warps=np.load(root/f'gmc{n}.npy')
    scores=[]
    for base in 'ABDE':
        with contextlib.redirect_stdout(io.StringIO()):
            p,feats,emb=track(data,warps,base)
        ids=teams(p,feats)
        for method in {'A':'A','B':'BC','D':'D','E':'EF'}[base]:
            q=p.copy() if method==base else link(p,emb)
            agg=aggregate_teams(q,ids,[feats[i] for i in ids])
            voted=team_votes(agg) if agg.team_before_refinement.isin([0,1]).any() else agg
            q['offline']=voted.team
            q['keep']=q.groupby('track_id').pitch.transform(lambda s:s.rolling(5,center=True,min_periods=1).mean())>=.5
            q.to_csv(folder/f'{tag}_{method}.csv.gz',index=False)
            for pitch in [0,1]:
                r=q[q.keep] if pitch else q
                if not pitch or len(r)!=len(q):measures=list(evaluate(r,gt))
                for vote,m in enumerate(measures):
                    scores.append(dict(model=tag,clip=n,game=9 if n>150 else 8,method=method,vote=vote,pitch=pitch,removed=len(q)-len(r),**m))
            print(n,tag,method,len(q),round(measures[0]['idf1'],4),round(time.time()-started,1),flush=True)
    assert len(scores)==24
    pd.DataFrame(scores).to_csv(dest,index=False)
if __name__=='__main__':
    tag=sys.argv[1]
    for n in [151,157,163,170,136,139,145]:
        while not (root/str(n)/'ready').exists() or not (root/f'gmc{n}.npy').exists():time.sleep(3)
        run(n,tag)

