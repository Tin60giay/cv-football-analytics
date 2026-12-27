import os,sys,json,hashlib,time
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',YOLO_OFFLINE='true')
from pathlib import Path
sys.path[:0]=['src','outputs/three_models']
from full_people import d,pitch,jersey_feature,cv2,torch,np,NAMES,SportsEncoder
from ultralytics import YOLO
from concurrent.futures import ThreadPoolExecutor
root=Path('outputs/ablation7')
cv2.setNumThreads(2)
paths={'v7':Path('assets/models/detector_best34.pt'),'v8':Path.home()/'Downloads/V8_game8_20e.pt','11m':next(Path('..').glob('ket_qua_train_yolo11m*/**/weights/best.pt'))}
paths['osnet']=Path('assets/models/osnet_sportsmot_state.pt')
(root/'models.json').write_text(json.dumps({k:[str(p),hashlib.sha256(p.read_bytes()).hexdigest()] for k,p in paths.items()},indent=2))
encoder=SportsEncoder(paths.pop('osnet'),batch=80)
nets={k:YOLO(str(p)) for k,p in paths.items()}
for net in nets.values():assert list(net.names.values())==NAMES
pool=ThreadPoolExecutor(3)
def metadata(im,arrs):
    mask=pitch(im)
    data=[]; crops=[]
    for a in arrs:
        for j,(x,y,X,Y,c,k) in enumerate(a):
            feat=jersey_feature(im,[x,y,X,Y],np.delete(a,j,axis=0)[:,:4])
            crop=im[max(int(y),0):int(Y),max(int(x),0):int(X)]
            crops.append(cv2.resize(crop,(128,256)) if crop.size else np.zeros((256,128,3),np.uint8))
            data.append([x,y,X,Y,c,k,mask[min(269,int(Y/4)),min(479,int((x+X)/8))],*(feat if feat is not None else [np.nan]*6)])
    return data,crops
for num in [151,157,163,170,136,139,145]:
    s=f'SNMOT-{num}'; folder=root/str(num);folder.mkdir(exist_ok=True)
    assert d.clips[s]['game']==('9' if num>=150 else '8')
    start=time.time()
    if (folder/'ready').exists():continue
    for t in range(0,750,50):
        fn=folder/f'{t}.npz'
        if fn.exists():continue
        cache={}
        for i in range(t,t+50,10):
            ims=list(pool.map(lambda f:d.image(s,f),range(i,i+10)))
            arrs=[]
            for tag,net in nets.items():
                results=net.predict(ims,device=0,imgsz=1280,conf=.25,iou=.7,verbose=False,quantize=16)
                arrs.append([r.boxes.data.cpu().numpy() for r in results])
            batches=[[a[j][a[j][:,5]!=3] for a in arrs] for j in range(10)]
            items=list(pool.map(metadata,ims,batches))
            crops=[c for _,cs in items for c in cs]
            with torch.autocast('cuda',dtype=torch.float16):v=encoder.encode(crops)
            assert np.isfinite(v).all()
            j0=0
            for j,(rows,_) in enumerate(items):
                a0=0
                for tag,a in zip(nets,batches[j]):
                    n=len(a)
                    cache[tag+'_'+str(i+j)]=np.c_[np.asarray(rows[a0:a0+n],np.float32).reshape(n,13),v[j0:j0+n]]
                    a0+=n;j0+=n
        np.savez(folder/'tmp.npz',**cache)
        (folder/'tmp.npz').replace(fn)
        print(num,t+50,round(time.time()-start,1),flush=True)
    (folder/'ready').write_text(s)
