from roles import *
import cv2 as cv,hashlib
from ultralytics import YOLO
from cvfootball.pipeline import jersey_feature
base=Path('datasets/bench5')
def sources():
    for s in dev+hold[:2]:
        yield s,[base/s/'img1'/f'{f+1:06}.jpg' for f in range(0,750,25)]
    files=sorted((base/'outside').glob('*.jpg'))
    assert len(files)==372
    for s in sorted(set(p.name.split('_')[0] for p in files)):
        yield s,[p for p in files if p.name.startswith(s+'_')]
def run():
    models=json.loads((old/'models.json').read_text())
    cv.setNumThreads(1)
    for tag in ['v8','11m','v7']:
        path,h=models[tag]
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
        net=YOLO(path)
        for s,files in sources():
            fn=root/f'det_{tag}_{s}.csv'
            if fn.exists():continue
            rows=[]
            for i in range(0,len(files),5):
                ims=[cv.imread(str(p)) for p in files[i:i+5]]
                results=net.predict(ims,device=0,imgsz=1280,conf=.25,iou=.7,verbose=False,quantize=16)
                for j,(im,r) in enumerate(zip(ims,results)):
                    a=r.boxes.data.cpu().numpy()
                    for n,b in enumerate(a):
                        cls=net.names[int(b[5])]
                        if cls=='ball':continue
                        v=jersey_feature(im,b[:4],np.delete(a,n,axis=0)[:,:4]) if tag=='v8' else None
                        rows.append([i+j,cls,*b[:5],*(v if v is not None else [np.nan]*6)])
            pd.DataFrame(rows,columns=['frame','cls',*box,'conf','L','a','b','mL','ma','mb']).to_csv(fn,index=False)
            print(tag,s,flush=True)
if __name__=='__main__':run()
