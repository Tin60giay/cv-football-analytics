from pathlib import Path
import zipfile,sys,json
import numpy as np,cv2
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'src'))
from cvfootball.data import SoccerData,NAMES
from cvfootball.ball_specialist import crop_labels
data=SoccerData(base.parent)
target=base/'colab_upload/V8/soccer_v8.zip'
clips=['SNMOT-'+str(i) for i in [151,157,163,170,136,139,145]]
counts=dict(train=0,val=0,test=0,crops=0)
rng=np.random.default_rng(42)
spec={}
with zipfile.ZipFile(target.with_suffix('.partial'),'w',allowZip64=True) as out:
    def put(name,b):
        out.writestr(name,b,compress_type=0 if name.endswith('.jpg') else 8)
    for seq,m in sorted(data.clips.items()):
        game=m['game']
        split,step={'9':('val',15),'8':('test',25)}.get(game,('train',5))
        assert game in ('4','6','7','8','9','11')
        g=data.gt(seq)
        n,w,h=[int(m['info'][k]) for k in ('seqlength','imwidth','imheight')]
        assert n==750 and w==1920 and h==1080 and int(m['info']['framerate'])==25
        spec[seq]=[game,split,m['split']]
        if seq in clips:put('gt/'+seq+'.csv',g.to_csv(index=False))
        frames=dict(tuple(g.groupby('frame')))
        chosen=list(range(0,n,step))
        positives=sorted(set(g.loc[g.cls=='ball','frame'])&set(chosen))
        crops=set(rng.choice(positives,min(25,len(positives)),replace=False)) if split=='train' else set()
        for f in (range(n) if seq in clips else chosen):
            name=f'{seq}_{f:04d}'
            raw=data.image_bytes(seq,f)
            if f%step:
                put('extra/'+name+'.jpg',raw)
                continue
            rows=frames.get(f,g.iloc[:0])
            labs=[];balls=[]
            for b in rows.itertuples():
                if b.cls not in NAMES:continue
                x,y,X,Y=max(0,b.x1),max(0,b.y1),min(w,b.x2),min(h,b.y2)
                if X<=x or Y<=y:continue
                line=f'{(x+X)/2/w:.8f} {(y+Y)/2/h:.8f} {(X-x)/w:.8f} {(Y-y)/h:.8f}'
                labs.append(str(NAMES.index(b.cls))+' '+line)
                if b.cls=='ball':balls.append([x,y,X,Y])
            put(f'main/images/{split}/{name}.jpg',raw)
            put(f'main/labels/{split}/{name}.txt','\n'.join(labs))
            put(f'ball/labels/{split}/{name}.txt','\n'.join('0'+l[1:] for l in labs if l.startswith('3 ')))
            counts[split]+=1
            if f in crops and balls:
                left,top,right,bottom=balls[0];size=int(rng.uniform(.4,.65)*h)
                x=int(np.clip((left+right)/2-size*rng.uniform(.2,.8),0,w-size))
                y=int(np.clip((top+bottom)/2-size*rng.uniform(.2,.8),0,h-size))
                crop=cv2.imdecode(np.frombuffer(raw,np.uint8),1)[y:y+size,x:x+size]
                label=crop_labels(np.array(balls),(x,y,size,size))
                if label.strip():
                    put('ball/images/train/'+name+'_crop.jpg',cv2.imencode('.jpg',crop)[1].tobytes())
                    put('ball/labels/train/'+name+'_crop.txt',label)
                    counts['crops']+=1
        print(seq,counts,flush=True)
    with zipfile.ZipFile(base/'kaggle/v7/cvfootball_v7_assets.zip') as z:
        for name in ['detector_best34.pt','osnet_sportsmot_state.pt']:put(name,z.read(name))
    put('manifest.json',json.dumps(dict(counts=counts,clips=clips,spec=spec,names=NAMES)))
target.with_suffix('.partial').replace(target)
print(target.stat().st_size)
