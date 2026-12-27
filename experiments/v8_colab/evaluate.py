from train import *
import numpy as np, pandas as pd, cv2, time, subprocess
from types import SimpleNamespace
from collections import defaultdict
from cvfootball.pipeline import (iou,jersey_feature,TeamEstimator,BallTrajectory,tracking_metrics,draw_overlay)
from cvfootball.offline_refinement import SportsEncoder,tracklet_features,connect_tracklets,aggregate_teams
from screen import BOX,ball_score,path,fill,team_votes,bridge
from scipy.optimize import linear_sum_assignment
from ultralytics.utils.metrics import ap_per_class
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT
from tracker.Deep_EIoU import Deep_EIoU
from Tracklet import Tracklet
import refine_tracklets as gta

META=json.loads((DATA/'manifest.json').read_text())
CLIPS=['SNMOT-151','SNMOT-136'] if SMALL else META['clips']
N=24 if SMALL else 750
RAW=['frame','cls','conf']+BOX
def split(s):return META['spec'][s][1]
def imagefile(s,i):
    name=f'{s}_{i:04d}.jpg'
    f=DATA/'main/images'/split(s)/name
    return f if f.exists() else DATA/'extra'/name
class Frames:
    def image(self,s,i):
        x=cv2.imread(str(imagefile(s,i)))
        if x is None:raise IOError((s,i))
        return x
frames=Frames()

def export(df,file):
    file.parent.mkdir(parents=True,exist_ok=True)
    tmp=file.with_name(file.name+'.tmp')
    df.to_csv(tmp,index=False,compression='gzip' if file.suffix=='.gz' else None)
    tmp.replace(file)

def predict(tag):
    folder=OUT/tag/'detections'
    def complete(s):
        info=folder/(s+'.json')
        csv=folder/(s+'.csv.gz')
        return info.is_file() and csv.is_file() and sha(csv)==json.loads(info.read_text())['sha']
    if all(complete(s) for s in ['val','test']+CLIPS):
        print(tag,'detections already complete')
        return
    from ultralytics import YOLOE
    if tag=='E':
        m=YOLOE('yoloe-26x-seg.pt')
        m.set_classes(['soccer player','soccer goalkeeper','soccer referee','soccer ball'])
        labels=NAMES
    else:
        m=YOLO(str(DATA/'detector_best34.pt' if tag=='V7' else OUT/tag/'best.pt'))
        labels=[str(m.names[i]).lower() for i in range(len(m.names))]
        if set(labels)!=set(['ball'] if tag=='P2' else NAMES):raise ValueError(labels)
    folder.mkdir(exist_ok=True,parents=True)
    batch=1 if SMALL or tag=='E' or os.environ.get('V8_LOW_VRAM') else (6 if BIG else 2)
    for s in ['val','test']+CLIPS:
        csv=folder/(s+'.csv.gz')
        info=folder/(s+'.json')
        if info.exists() and csv.exists() and sha(csv)==json.loads(info.read_text())['sha']:continue
        files=([imagefile(s,f) for f in range(N)] if s in CLIPS else
               sorted((DATA/'main/images'/s).glob('*.jpg'))[:8 if SMALL else None])
        rows=[]
        start=time.perf_counter()
        for k in range(0,len(files),batch):
            group=files[k:k+batch]
            ims=[cv2.imread(str(f)) for f in group]
            results=m.predict(ims,device=0,imgsz=SIZE,conf=.05 if s in CLIPS else .001,
                              iou=.7,quantize=16,verbose=False,max_det=300,rect=True)
            for j,r in enumerate(results):
                for x,y,X,Y,c,i in r.boxes.data.cpu().numpy():
                    rows.append([k+j,labels[int(i)],c,x,y,X,Y])
        sec=time.perf_counter()-start
        pred=pd.DataFrame(rows,columns=RAW)
        export(pred,csv)
        stats=dict(tag=tag,sample=s,frames=len(files),read_inference_fps=len(files)/sec,gpu=GPU,sha=sha(csv))
        if s not in CLIPS:stats.update(ap(pred,files,tag))
        atomic_json(info,stats)
        print(stats,flush=True)

def ap(pred,files,tag):
    # All models use identical GT geometry and confidence-sorted, class-specific matches.
    target=[]; ids=[]; conf=[]; correct=[]
    groups={i:p for i,p in pred.groupby('frame')}
    for i,f in enumerate(files):
        labs=DATA/'main/labels'/f.parent.name/(f.stem+'.txt')
        gt=np.array([list(map(float,l.split())) for l in labs.read_text().splitlines() if l.strip()]).reshape(-1,5)
        if tag=='P2':gt=gt[gt[:,0]==3]
        target.extend(gt[:,0])
        if i not in groups:continue
        boxes=np.c_[gt[:,1:3]-gt[:,3:]/2,gt[:,1:3]+gt[:,3:]/2]*[1920,1080,1920,1080]
        p=groups[i].sort_values('conf',ascending=False)
        overlaps=iou(p[BOX],boxes)
        used=np.zeros((10,len(gt)),bool)
        for j,c in enumerate(p.cls):
            idx=NAMES.index(c);ids.append(idx);conf.append(p.conf.iloc[j])
            scores=np.where(gt[:,0]==idx,overlaps[j],-1)
            hits=np.zeros(10,bool)
            if len(gt) and scores.max()>=.5:
                avail=np.where(used,-1,scores)
                match=avail.argmax(1)
                hits=avail[np.arange(10),match]>=np.linspace(.5,.95,10)
                used[np.arange(10)[hits],match[hits]]=True
            correct.append(hits)
    if not ids:
        return {'mAP50_95':0.,**{NAMES[int(i)]+metric:0. for i in set(target) for metric in ['_AP50','_AP50_95']}}
    result=ap_per_class(np.array(correct),np.array(conf),np.array(ids),np.array(target),plot=False)
    out={}
    for idx,vals in zip(result[6],result[5]):
        out[NAMES[idx]+'_AP50']=float(vals[0])
        out[NAMES[idx]+'_AP50_95']=float(vals.mean())
    out['mAP50_95']=float(result[5].mean())
    return out

def raw(tag,s):
    return pd.read_csv(OUT/tag/'detections'/(s+'.csv.gz'))

def balls(tag,s):
    dest=OUT/tag/'balls'
    if (dest/(s+'.json')).exists():
        items=json.loads((dest/(s+'.json')).read_text())
        if all((dest/(s+'_'+x['method']+'.csv')).exists() for x in items):return
    g=pd.read_csv(DATA/'gt'/(s+'.csv'))
    g=g[(g.frame<N)&(g.cls=='ball')]
    r=raw(tag,s)
    r=r[r.cls.eq('ball')].astype({'conf':float,**{k:float for k in BOX}})
    by={i:a[BOX+['conf']].to_numpy(float) for i,a in r.groupby('frame')}
    v=BallTrajectory(5)
    old=np.full((N,4),np.nan)
    observed=old.copy()
    for f in range(N):
        b,kind,_=v.update(by.get(f,[]),.25)
        if b is not None:
            old[f]=b
            if kind=='observed':observed[f]=b
    top=r[r.conf>=.15].sort_values('conf',ascending=False).drop_duplicates('frame').set_index('frame')
    base=path(r,N)
    methods={'V7gate':old,'observed':observed,'top1':top.reindex(range(N))[BOX].to_numpy(float),
             'path0':base,'path3':fill(base,3),'path6':fill(base,6)}
    rows=[]
    for method,b in methods.items():
        rows.append(dict(tag=tag,seq=s,split=split(s),method=method,**ball_score(b,g)))
        q=pd.DataFrame(b,columns=BOX)
        q['frame']=q.index
        q['source']=np.where(np.isfinite((base if method.startswith('path') else observed)[:,0]) |
                             (method=='top1'),'observed','predicted')
        export(q.dropna(),dest/(s+'_'+method+'.csv'))
    atomic_json(dest/(s+'.json'),rows)

def tracker(deep):
    args=yaml.safe_load((HERE/'botsort_local.yaml').read_text())
    if deep:
        args.update(with_reid=True,occ_iou_thresh=.5,occ_sim_thresh=.7,occ_buffer_frames=24,
                    appearance_thresh=.25)
        return Deep_EIoU(SimpleNamespace(**args),frame_rate=25)
    return BOTSORT(SimpleNamespace(**args))

def associate(s,r,encoder,deep):
    arrays={i:a[BOX+['conf','cls']].to_numpy(float) for i,a in r.groupby('frame')}
    features=[];items=[];emb={}
    track=tracker(deep)
    for f in range(N):
        img=frames.image(s,f)
        a=arrays.get(f,np.empty((0,6))).astype(np.float32)
        if f<100 and f%5==0:
            for j,b in enumerate(a):
                if b[5]==0 and b[4]>=.45:
                    feat=jersey_feature(img,b[:4],np.delete(a,j,axis=0)[:,:4])
                    if feat is not None:features.append(feat)
        if deep:
            crops=[]
            for x,y,X,Y in a[:,:4].astype(int):
                crop=img[max(0,y):max(0,Y),max(0,x):max(0,X)]
                crops.append(crop if crop.size else np.zeros((16,8,3),np.uint8))
            vec=encoder.encode(crops)
            targets=track.update(a[:,:5].copy(),vec.copy())
            tracks=[]
            if targets and len(a):
                overlap=iou([t.tlbr for t in targets],a[:,:4])
                for i,j in zip(*linear_sum_assignment(-overlap)):
                    if overlap[i,j]>.1:
                        t=targets[i]
                        tracks.append([*t.tlbr,t.track_id,a[j,4],0,j])
                        emb[(int(t.track_id),f)]=vec[j]
        else:
            x=a.copy();x[:,5]=0
            tracks=track.update(Boxes(x,img.shape[:2]).numpy(),img)
        for x,y,X,Y,tid,c,_,j in tracks:
            j=int(j)
            feature=jersey_feature(img,[x,y,X,Y],np.delete(a,j,axis=0)[:,:4])
            items.append((f,int(tid),float(c),int(a[j,5]),[x,y,X,Y],feature))
    team=TeamEstimator(features,42)
    roles=defaultdict(lambda:np.zeros(3))
    rows=[]
    for f,tid,c,k,b,feature in items:
        roles[tid][k]+=c
        role=NAMES[np.argmax(roles[tid])]
        t,tc=team.predict(feature,tid,c) if role=='player' else (-1,0.)
        rows.append([f,tid,role,t,tc,c,0,*b])
    p=pd.DataFrame(rows,columns=['frame','track_id','cls','team','team_conf','conf','scene_id']+BOX).astype({'frame':int,'team':int,'track_id':int,**{k:float for k in BOX}})
    assert not p.duplicated(['frame','track_id']).any()
    return p,emb

def link(p,emb):
    # Map the upstream split/merge results back to original detector rows.
    if p.empty:return p.copy()
    tracks={};idx={}
    for tid,a in p.groupby('track_id'):
        boxes=a[BOX].to_numpy(float)
        boxes[:,2:]-=boxes[:,:2]
        for i,f,b in zip(a.index,a.frame,boxes):
            idx.setdefault((int(f),*b),[]).append(i)
        tracks[tid]=Tracklet(tid,a.frame.tolist(),a.conf.tolist(),boxes.tolist(),
                             [emb[tid,f].tolist() for f in a.frame])
    dx,dy=gta.get_spatial_constraints(tracks,1.)
    tr=gta.split_tracklets(tracks,eps=.7,max_k=3,min_samples=10,len_thres=100)
    dist=gta.get_distance_matrix(tr)
    merged=gta.merge_tracklets(tr,{},dist,'clip',dx,dy,.4)
    result=p.copy()
    result['track_id_raw']=p.track_id
    # Preserve split noise points with separate IDs, no deletion of detections.
    result['track_id']=p.track_id+max(merged)+1
    for tid,a in merged.items():
        for f,b in zip(a.times,a.bboxes):
            result.at[idx[int(f),*b].pop(0),'track_id']=tid
    if result.duplicated(['frame','track_id']).any():raise ValueError('GTA overlap')
    return result

def people(tag,s,deep,encoder):
    dest=OUT/tag/'tracks'
    name='Deep' if deep else 'BoT'
    info=dest/f'{s}_{name}.json'
    if info.exists():
        items=json.loads(info.read_text())
        if all((dest/(s+'_'+x['method']+'.csv.gz')).exists() for x in items):return
    t=time.perf_counter()
    g=pd.read_csv(DATA/'gt'/(s+'.csv'))
    g=g[g.frame<N]
    r=raw(tag,s)
    r=r[(r.cls!='ball')&(r.conf>=.10)].copy()
    r['cls']=r.cls.map(NAMES.index)
    p,emb=associate(s,r,encoder,deep)
    online=time.perf_counter()-t
    if p.empty:
        refined=p.copy()
        refined['team_before_refinement']=refined.team
    else:
        ids,v,j=tracklet_features(frames,s,p,encoder,WORK/'features')
        refined=link(p,emb) if deep else connect_tracklets(p,ids,v,.25,100,.12)[0]
        refined=aggregate_teams(refined,ids,j)
    refined_time=time.perf_counter()-t
    version='GTA' if deep else 'V7'
    vote=team_votes(refined) if refined.team_before_refinement.isin([0,1]).any() else refined.copy()
    variants={name:p,version:refined,version+'Vote':vote,version+'Bridge':bridge(refined)}
    results=[]
    for method,q in variants.items():
        assert not q.duplicated(['frame','track_id']).any()
        export(q,dest/f'{s}_{method}.csv.gz')
        results.append(dict(tag=tag,seq=s,split=split(s),method=method,online_seconds=online,
                            refined_seconds=refined_time,**tracking_metrics(q,g,N)))
    atomic_json(info,results)
    print(name,tag,s,len(p),round(refined_time,1),flush=True)

def render(tag,method,balltag,bmethod,s,label):
    dest=OUT/'videos'/f'{s}_{label}.mp4'
    if dest.exists() and label=='control':return
    p=pd.read_csv(OUT/tag/'tracks'/f'{s}_{method}.csv.gz')
    b=pd.read_csv(OUT/balltag/'balls'/f'{s}_{bmethod}.csv')
    assert not b.frame.duplicated().any()
    group=lambda df:{i:q.to_dict('records') for i,q in df.groupby('frame')}
    ps,bs=group(p),group(b)
    temp=WORK/'render.mp4'
    writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),25,(1920,1080))
    if not writer.isOpened():raise RuntimeError('mp4v unavailable')
    try:
        for i in range(N):
            im=draw_overlay(frames.image(s,i),ps.get(i,[]),bs.get(i,[]),i)
            for row in bs.get(i,[]):
                x=int((row['x1']+row['x2'])/2);y=int(row['y1'])-10
                if row['source']=='observed':
                    cv2.fillConvexPoly(im,np.int32([[x-8,y-16],[x+8,y-16],[x,y]]),(0,255,255))
            writer.write(im)
    finally:writer.release()
    if shutil.which('ffmpeg'):
        h264=WORK/'demo.mp4'
        subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(temp),'-vcodec','libx264','-preset','veryfast','-crf','20','-movflags','+faststart',str(h264)],check=True)
        temp=h264
    cap=cv2.VideoCapture(str(temp))
    ok=cap.read()[0] and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==N
    cap.release()
    if not ok:raise IOError('Incomplete demo')
    copy(temp,dest)

def readstats(tags,kind):
    rows=[]
    for tag in tags:
        for f in (OUT/tag/kind).glob('*.json'):
            item=json.loads(f.read_text())
            rows.extend(item if isinstance(item,list) else [item])
    return pd.DataFrame(rows)

def summarize(tags):
    a=readstats(tags,'detections')
    export(a,OUT/'detectors.csv')
    b=readstats(tags,'balls')
    p=readstats(tags,'tracks')
    for key,df in [('ball',b),('people',p)]:
        if df.empty:continue
        export(df,OUT/(key+'_clips.csv'))
        cols=['split','tag','method']
        summary=df.groupby(cols).mean(numeric_only=True)
        for col in ['num_switches','num_fragmentations','num_false_positives','num_misses','tp','gt','pred']:
            if col in df:summary[col]=df.groupby(cols)[col].sum()
        summary['clips']=df.groupby(cols).size()
        export(summary.reset_index(),OUT/(key+'_summary.csv'))
    if p.empty or b.empty:raise ValueError('No completed tracking or ball evaluations')
    required=sum(split(s)=='val' for s in CLIPS)
    def rank(file):
        x=pd.read_csv(OUT/file)
        return x[(x.split=='val')&(x.clips==required)]
    bp=rank('ball_summary.csv').sort_values(['f1','precision'],ascending=False)
    pp=rank('people_summary.csv').sort_values(['idf1','team_accuracy_matched','num_switches'],ascending=[False,False,True])
    if pp.empty or bp.empty:raise RuntimeError('Chưa đủ clip validation')
    win=pp.iloc[0];ball=bp.iloc[0]
    choice=[win.tag,win.method,ball.tag,ball.method]
    atomic_json(OUT/'choice.json',dict(people=choice[:2],ball=choice[2:],selection='game 9 only; IDF1 then team accuracy then fewer switches; F1 then precision',quick=SMALL))
    print('VAL selection',choice)
    for s in CLIPS:
        if split(s)=='test':
            render('V7','V7','V7','V7gate',s,'control')
            render(*choice,s,'selected')

if __name__=='__main__':
    op,*tags=sys.argv[1:]
    if op=='report':summarize(tags)
    elif op=='detect':
        try:predict(tags[0])
        except torch.cuda.OutOfMemoryError:
            if os.environ.get('V8_LOW_VRAM'):raise
            os.environ['V8_LOW_VRAM']='1'
            os.execv(sys.executable,[sys.executable,*sys.argv])
        for s in CLIPS:balls(tags[0],s)
    elif op in ['bot','deep']:
        enc=SportsEncoder(DATA/'osnet_sportsmot_state.pt',batch=32 if BIG else 12)
        for s in CLIPS:people(tags[0],s,op=='deep',enc)
    else:raise ValueError(op)
