import sys,configparser
sys.path.insert(0,'experiments/bench5')
from predict import *
import study as st
from ultralytics.trackers.utils.gmc import GMC
from ultralytics import YOLO
from full_people import SportsEncoder,jersey_feature,torch
import hashlib
base=Path('datasets/round12')
out=Path('outputs/round12')
clips=sys.argv[1:]
def length(s):
    cfg=configparser.ConfigParser()
    cfg.read(base/s/'seqinfo.ini')
    return cfg.getint('Sequence','seqLength')
def read(s,i):
    im=cv.imread(str(base/s/'img1'/f'{i+1:06}.jpg'))
    assert im is not None
    return im
def gmc(s):
    p=out/f'gmc{s}.npy'
    if not p.exists():
        g=GMC(method='sparseOptFlow')
        a=np.stack([g.apply(read(s,i)) for i in range(length(s))])
        assert np.isfinite(a).all()
        np.save(p,a)
    return np.load(p)
def extract(s,net,enc):
    data=[]
    for t in range(0,length(s),10):
        fn=out/f'{s}_{t}.npz'
        if fn.exists():
            with np.load(fn) as z:data.extend(z[k] for k in z.files)
            continue
        ims=[read(s,f) for f in range(t,min(length(s),t+10))]
        results=net.predict(ims,device=0,imgsz=1280,conf=.25,iou=.7,verbose=False,quantize=16)
        crops=[];rows=[]
        for im,r in zip(ims,results):
            arr=r.boxes.data.cpu().numpy()
            a=arr[arr[:,5]!=3]
            batch=[]
            for j,(x,y,X,Y,c,k) in enumerate(a):
                feat=jersey_feature(im,[x,y,X,Y],np.delete(a,j,axis=0)[:,:4])
                crop=im[max(int(y),0):int(Y),max(int(x),0):int(X)]
                crops.append(cv.resize(crop,(128,256)) if crop.size else np.zeros((256,128,3),np.uint8))
                batch.append([x,y,X,Y,c,k,1,*(feat if feat is not None else [np.nan]*6)])
            rows.append(np.asarray(batch,np.float32).reshape(-1,13))
        with torch.autocast('cuda',dtype=torch.float16):v=enc.encode(crops)
        assert np.isfinite(v).all()
        segments=np.split(v,np.cumsum(list(map(len,rows)))[:-1])
        chunk=[np.c_[a,w] for a,w in zip(rows,segments)]
        np.savez(fn,*chunk)
        data.extend(chunk)
        if t%100==0:print(s,t,flush=True)
    assert len(data)==length(s)
    return data
def main():
    for s in clips:
        gmc(s);print(s,'GMC',flush=True)
    if '--gmc' in sys.argv:return
    models=json.loads(Path('outputs/ablation7/models.json').read_text())
    for tag in ['osnet','v8']:
        p,sha=models[tag]
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha
    net=YOLO(models['v8'][0])
    assert list(net.names.values())==st.NAMES
    enc=SportsEncoder(models['osnet'][0],batch=80)
    for s in clips:
        dest=out/f'{s}_tracks.csv'
        if dest.exists():continue
        p,feats,emb=st.track(extract(s,net,enc),gmc(s),'B')
        ids=st.teams(p,feats)
        q=st.link(p,emb)
        agg=st.aggregate_teams(q,ids,[feats[i] for i in ids])
        voted=st.team_votes(agg) if agg.team_before_refinement.isin([0,1]).any() else agg
        q['team']=voted.team
        q['config']='C+V'
        q.to_csv(dest,index=False)
        np.save(out/f'{s}_feature.npy',np.array([np.r_[feat if feat is not None else [np.nan]*6,emb[tid,f]] for feat,tid,f in zip(feats,p.track_id,p.frame)]))
        print(s,len(q),flush=True)
if __name__=='__main__':main()
