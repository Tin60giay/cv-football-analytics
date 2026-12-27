"""Compare full-frame versus sliced-ball detection across ALL validation sequences."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT/'src'))

def main():
    from ultralytics import YOLO
    from cvfootball.data import SoccerData,atomic_json
    from cvfootball.pipeline import greedy_hits
    from cvfootball.small_ball import sliced_ball_predictions,merge_ball_candidates
    data=SoccerData(PROJECT.parent);out=PROJECT/'outputs/upstream_upgrade_v7/ball_validation';out.mkdir(parents=True,exist_ok=True)
    source=str(PROJECT/'assets/models/detector_best34.pt')
    model=YOLO(source);records=[];gt_rows=[];keys=[]
    for seq,m in sorted(data.clips.items()):
        if str(m['game'])!='9':continue
        for frame in np.linspace(0,int(m['info']['seqlength'])-1,6,dtype=int):keys.append((seq,int(frame)))
    print('Ball VAL:',len(keys),'frames spanning all validation clips',flush=True)
    try:
        for i,(seq,frame) in enumerate(keys):
            img=data.image(seq,frame)
            # Explicit classes=None: reset the class filter after tiled ball-only calls.
            full=model.predict(img,device=0,imgsz=1280,conf=.05,classes=None,iou=.7,quantize=16,verbose=False)[0].boxes.data.cpu().numpy()
            full=full[full[:,5]==3,:5]
            tile=sliced_ball_predictions(model,img,batch=2)
            merged=merge_ball_candidates(full,tile)
            for profile,boxes in [('full',full),('sliced',merged)]:
                for box in boxes:records.append(dict(seq=seq,frame=frame,profile=profile,x1=box[0],y1=box[1],x2=box[2],y2=box[3],conf=box[4]))
            gt=data.gt(seq);gt_rows.extend(gt[(gt.frame==frame)&(gt.cls=='ball')].assign(seq=seq).to_dict('records'))
            if (i+1)%20==0:print(f'Ball VAL {i+1}/{len(keys)}',flush=True)
        raw=pd.DataFrame(records,columns=['seq','frame','profile','x1','y1','x2','y2','conf']);gt=pd.DataFrame(gt_rows)
        raw.to_csv(out/'raw.csv',index=False);gt.to_csv(out/'gt.csv',index=False)
        metrics=[];gf=dict(tuple(gt.groupby(['seq','frame'])))
        for profile in ['full','sliced']:
            subset=raw[raw.profile==profile];hits=[]
            for key,p in subset.groupby(['seq','frame']):hits.append(greedy_hits(p,gf.get(key,gt.iloc[:0])))
            matched=pd.concat(hits) if hits else subset.assign(hit=False)
            for confidence in np.arange(.05,.81,.05):
                kept=matched[matched.conf>=confidence];tp=int(kept.hit.sum());fp=len(kept)-tp;fn=len(gt)-tp
                precision=tp/max(tp+fp,1);recall=tp/max(tp+fn,1)
                metrics.append(dict(profile=profile,confidence=round(float(confidence),2),TP=tp,FP=fp,FN=fn,
                    precision=precision,recall=recall,F1=2*precision*recall/max(precision+recall,1e-9)))
        table=pd.DataFrame(metrics);table.to_csv(out/'comparison.csv',index=False)
        best=table.loc[table.groupby('profile').F1.idxmax()].to_dict('records')
        a=next(r for r in best if r['profile']=='full');b=next(r for r in best if r['profile']=='sliced')
        selected='sliced' if b['F1']>=a['F1']+.02 and b['precision']>=a['precision']-.05 else 'full'
        atomic_json(out/'selection.json',dict(selected=selected,best=best,frames=len(keys),
            scope='development validation operating points; not COCO AP or final test',
            principle='overlapping tile inference, inspired by SAHI https://github.com/obss/sahi'))
        print(json.dumps(dict(selected=selected,best=best),indent=2),flush=True)
    finally:data.close()

if __name__=='__main__':main()
