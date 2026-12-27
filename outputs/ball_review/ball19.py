import cv2, numpy as np, torch, hashlib, zipfile, time, json, sys, gc
from pathlib import Path
from ultralytics import YOLO
cloud=Path('/content').exists()
torch.set_num_threads(1)
cv2.setNumThreads(1)
torch.cuda.set_per_process_memory_fraction(.19 if cloud else .43)
root=Path('/content/drive/MyDrive/CVFootball_V8')
out=Path('/content') if cloud else Path('outputs/ball_review')
archive=next(Path('/content/cvfootball_p2').glob('*/local/data.zip'),root.parent/'soccer_v8.zip') if cloud else Path('colab_upload/V8/soccer_v8.zip')
z=zipfile.ZipFile(archive)
files={Path(x).stem:x for x in z.namelist() if x.endswith('.jpg') and not '/train/' in x}
if cloud:
    p=Path('/content/p2_snap.pt')
    if not p.exists(): p.write_bytes((root/'specialist/p2_1280_patience5_40e/best.pt').read_bytes())
    v=Path('/content/v7_ball.pt')
    v.write_bytes(z.read('detector_best34.pt'))
    assert hashlib.sha256(v.read_bytes()).hexdigest()=='7e59027f3cc1e270292fb12bfb52a6879331dc35eb50dbf583f73a4e4280703e'
    models={'P2':p,'V8':root/'solo/v8_patience_5/best.pt','V7':v}
else:
    models={'RF':Path('reproductions/roboflow_soccer/upstream/examples/soccer/data/football-ball-detection.pt')}
def run(name,w):
    m=YOLO(str(w))
    cls=0 if len(m.names)==1 else 3
    print(name,m.names,hashlib.sha256(w.read_bytes()).hexdigest(),flush=True)
    rows=[]
    tile=name=='RF'
    for s in [151,157,163,170,136,139,145]:
        t=time.time()
        for i in range(0,750,1 if tile else 3):
            ims=[cv2.imdecode(np.frombuffer(z.read(files[f'SNMOT-{s}_{f:04d}']),np.uint8),1) for f in range(i,i+(1 if tile else 3))]
            if tile:
                offsets=[(x,y) for x in (0,920) for y in (0,500)]
                ims=[ims[0][y:y+580,x:x+1000] for x,y in offsets]
            else: offsets=[(0,0)]*3
            res=m.predict(ims,imgsz=640 if tile else 1280,classes=[cls],conf=.025,half=True,device=0,verbose=False,max_det=20)
            for j,(r,(x,y)) in enumerate(zip(res,offsets)):
                for a,b,c,d,h,k in r.boxes.data.cpu().tolist():
                    rows.append([s,i if tile else i+j,a+x,b+y,c+x,d+y,h])
        print(name,s,len(rows),round(time.time()-t,1),flush=True)
        (out/(name+'.json')).write_text(json.dumps(rows))
    if cloud:
        with zipfile.ZipFile(out/'ball19.zip','w',8) as zz:
            for key in models:
                f=out/(key+'.json')
                if f.exists(): zz.write(f,f.name)
        (root/'ball19.zip').write_bytes((out/'ball19.zip').read_bytes())
for name,w in models.items():
    run(name,w)
    gc.collect()
    torch.cuda.empty_cache()
print('DONE')
