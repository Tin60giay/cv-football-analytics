from pathlib import Path
import sys,zipfile,hashlib,json,io
import numpy as np,pandas as pd,cv2
out=Path(__file__).resolve().parent
base=out.parents[2]
sys.path.insert(0,str(base/'src'))
from cvfootball.data import SoccerData,NAMES
from cvfootball.ball_specialist import crop_labels
d=SoccerData(base.parent)
z=zipfile.ZipFile(base/'colab_upload/V8/soccer_v8.zip')
manifest=json.loads(z.read('manifest.json'))
clips=manifest['clips']
if __name__=='__main__':
    data=[];counts=[]
    for seq,m in sorted(d.clips.items()):
        g=d.gt(seq)
        game,split,origin=manifest['spec'][seq]
        assert (m['game'],m['split'])==(game,origin)
        assert split=={'8':'test','9':'val'}.get(game,'train')
        b=g[g.cls=='ball'].copy()
        ids={int(k.split('_')[1]) for k,v in m['gameinfo'].items() if k.startswith('trackletid_') and 'ball' in v.lower().split(';')[0]}
        assert set(b.gt_id)<=ids
        b['cx']=b.x+b.w/2;b['cy']=b.y+b.h/2
        b['seq']=seq;b['split']=split
        b['n']=b.groupby('frame').frame.transform('size')
        b['out_of_bounds']=(b.x<0)|(b.y<0)|(b.x2>1920)|(b.y2>1080)
        b['invalid']=(b.w<=0)|(b.h<=0)
        one=b[b.n==1].set_index('frame')[['cx','cy']].reindex(range(750))
        step=np.hypot(one.cx.diff(),one.cy.diff())
        spike=(step>60)&(step.shift(-1)>60)&(np.hypot(one.cx.diff(2),one.cy.diff(2)).shift(-1)<30)
        gaps=one.cx.isna() & ~one.index.isin(b.frame)
        runs=gaps.groupby(gaps.ne(gaps.shift()).cumsum()).sum()
        data.append(b)
        counts.append(dict(seq=seq,split=split,game=game,origin=origin,seven=seq in clips,frames=750,empty=gaps.sum(),maxgap=runs.max(),multi=b.loc[b.n>1,'frame'].nunique(),balls=len(b),invalid=b.invalid.sum(),outside=b.out_of_bounds.sum(),jump60=(step>60).sum(),spike=spike.sum(),still10=(step.eq(0).rolling(10).sum()==10).sum(),median_w=b.w.median(),median_h=b.h.median()))
    t=pd.DataFrame(counts);allb=pd.concat(data)
    t.to_csv(out/'counts.csv',index=False);allb.to_csv(out/'balls.csv',index=False)
    print(t[t.seven].to_string(index=False),t.groupby(['split','origin']).sum(numeric_only=True).to_string(),sep='\n',flush=True)
    rng=np.random.default_rng(42)
    records=[];ncrop=0
    for seq,m in sorted(d.clips.items()):
        game,split,origin=manifest['spec'][seq]
        g=d.gt(seq)
        frames=dict(tuple(g.groupby('frame')))
        stride={'train':5,'val':15,'test':25}[split]
        chosen=range(0,750,stride)
        positives=sorted(set(g.loc[g.cls=='ball','frame']) & set(chosen))
        crops=set(rng.choice(positives,min(25,len(positives)),replace=False)) if split=='train' else set()
        if seq in clips:
            pd.testing.assert_frame_equal(g,pd.read_csv(io.BytesIO(z.read('gt/'+seq+'.csv'))),check_dtype=False)
        for f in (range(750) if seq in clips else chosen):
            key=f'{seq}_{f:04d}'
            raw=z.read(('extra/' if f%stride else f'main/images/{split}/')+key+'.jpg')
            assert raw==d.image_bytes(seq,f)
            records.append([key,split,hashlib.sha256(raw).hexdigest()])
            if f%stride:continue
            labs=[];balls=[]
            for r in frames[f].itertuples():
                if r.cls not in NAMES:continue
                x,y,X,Y=max(0,r.x),max(0,r.y),min(1920,r.x2),min(1080,r.y2)
                if x>=X or y>=Y:continue
                labs.append(f'{NAMES.index(r.cls)} {(x+X)/3840:.8f} {(y+Y)/2160:.8f} {(X-x)/1920:.8f} {(Y-y)/1080:.8f}')
                if r.cls=='ball':balls.append([x,y,X,Y])
            assert z.read(f'main/labels/{split}/{key}.txt').decode()=='\n'.join(labs)
            assert z.read(f'ball/labels/{split}/{key}.txt').decode()=='\n'.join('0'+l[1:] for l in labs if l.startswith('3 '))
            if f in crops and balls:
                l,t1,r,b=balls[0];s=int(rng.uniform(.4,.65)*1080)
                x=int(np.clip((l+r)/2-s*rng.uniform(.2,.8),0,1920-s))
                y=int(np.clip((t1+b)/2-s*rng.uniform(.2,.8),0,1080-s))
                label=crop_labels(np.array(balls),(x,y,s,s))
                if not label.strip():continue
                assert z.read('ball/labels/train/'+key+'_crop.txt').decode()==label
                crop=cv2.imdecode(np.frombuffer(raw,np.uint8),1)[y:y+s,x:x+s]
                jpg=z.read('ball/images/train/'+key+'_crop.jpg')
                assert jpg==cv2.imencode('.jpg',crop)[1].tobytes()
                records.append([key+'_crop',split,hashlib.sha256(jpg).hexdigest()])
                ncrop+=1
    assert len(records)==sum(k.endswith('.jpg') for k in z.namelist())
    h=pd.DataFrame(records,columns=['image','split','sha256'])
    h.to_csv(out/'images.csv',index=False)
    print('total',len(h),'crop',ncrop,'duplicate',h.sha256.duplicated().sum(),'cross', (h.groupby('sha256').split.nunique()>1).sum())

