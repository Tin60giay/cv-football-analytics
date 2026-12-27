"""Development comparison on identical saved detections; no detection or training.

Never selects a final-test result. The three familiar demo clips are development
examples. IDF1, switches and recall must be considered together.
"""
from pathlib import Path
import argparse
import json
import sys
import time
from collections import defaultdict
from types import SimpleNamespace

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--reid-model')
    parser.add_argument('--variants',nargs='+')
    args=parser.parse_args()
    import cv2
    import numpy as np
    import pandas as pd
    import ultralytics
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.trackers.basetrack import BaseTrack
    from ultralytics.utils import YAML
    from cvfootball.data import SoccerData,NAMES,atomic_json,sha256
    from cvfootball.pipeline import tracking_metrics
    encoder=None
    source=Path(args.source);output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    base=YAML.load(PROJECT/'configs/botsort_local.yaml')
    configs={'baseline':dict(base),
             'botsort_no_score_fusion':dict(base,fuse_score=False),
             'botsort_low_conf':dict(base,track_high_thresh=.2,track_low_thresh=.05,
                                     new_track_thresh=.3,track_buffer=100),
             'ocsort_byte':dict(YAML.load(Path(ultralytics.__file__).parent/'cfg/trackers/ocsort.yaml'),
                               track_high_thresh=.3,track_low_thresh=.1,new_track_thresh=.4,
                               track_buffer=50,use_byte=True),
             'deepocsort_motion':dict(YAML.load(Path(ultralytics.__file__).parent/'cfg/trackers/deepocsort.yaml'),
                                     track_high_thresh=.3,track_low_thresh=.1,new_track_thresh=.4,
                                     track_buffer=50,use_byte=True,with_reid=False),
             'tracktrack_motion':dict(YAML.load(Path(ultralytics.__file__).parent/'cfg/trackers/tracktrack.yaml'),
                                     track_high_thresh=.3,track_low_thresh=.1,new_track_thresh=.4,
                                     track_buffer=50,with_reid=False)}
    if args.reid_model:
        from cvfootball.identity import AppearanceEncoder
        encoder=AppearanceEncoder(args.reid_model,device=0,batch=16)
        configs['botsort_reid']=dict(base,with_reid=True,model='auto',proximity_thresh=.3,appearance_thresh=.9)
    if args.variants:configs={name:configs[name] for name in args.variants}
    atomic_json(output/'configs.json',configs)
    metrics=[];provenance=[];data=SoccerData(PROJECT.parent)
    try:
        for seq in ['SNMOT-139','SNMOT-136','SNMOT-145']:
            raw_path=source/f'{seq}_raw.csv';raw=pd.read_csv(raw_path)
            saved=pd.read_csv(source/f'{seq}_ball_trajectory.csv');n=len(saved)
            byframe=dict(tuple(raw.groupby('frame')))
            trackers={name:TRACKER_MAP[c['tracker_type']](SimpleNamespace(**c)) for name,c in configs.items()}
            counters={name:0 for name in configs}
            roles={name:defaultdict(lambda:np.zeros(3)) for name in configs}
            rows={name:[] for name in configs};hist_old=None;scene=0;t0=time.monotonic()
            fps=float(data.clips[seq]['info']['framerate'])
            for frame in range(n):
                img=data.image(seq,frame);h,w=img.shape[:2]
                hsv=cv2.cvtColor(cv2.resize(img,(160,90)),cv2.COLOR_BGR2HSV)
                hist=cv2.calcHist([hsv],[0,1],None,[16,16],[0,180,0,256]);cv2.normalize(hist,hist)
                cut=hist_old is not None and cv2.compareHist(hist_old,hist,cv2.HISTCMP_BHATTACHARYYA)>.65
                hist_old=hist
                if cut:
                    scene+=1
                    for name,tr in trackers.items():tr.reset();roles[name].clear()
                    counters={name:0 for name in configs}
                observed=byframe.get(frame,raw.iloc[:0])
                people=observed[observed.cls!='ball']
                boxes=people[['x1','y1','x2','y2','conf']].to_numpy()
                boxes=np.column_stack([boxes,np.zeros(len(boxes))]).astype(np.float32)
                classes=[NAMES.index(c) for c in people.cls]
                detections=Boxes(boxes,(h,w)).numpy()
                embeddings=encoder.encode(img,boxes[:,:4]) if encoder is not None else None
                for name,tracker in trackers.items():
                    # Ultralytics allocates IDs globally. Isolate that counter for
                    # each sequential variant so interleaving cannot change IDs.
                    BaseTrack._count=counters[name]
                    tracks=tracker.update(detections,img,feats=embeddings if configs[name].get('with_reid') else None)
                    counters[name]=BaseTrack._count
                    for x1,y1,x2,y2,tid,confidence,_,index in tracks:
                        idx=int(index);tid=scene*100000+int(tid)
                        observed_class=classes[idx];roles[name][tid][observed_class]+=float(confidence)
                        rows[name].append(dict(frame=frame,timestamp_s=frame/fps,scene_id=scene,
                            cls=NAMES[int(roles[name][tid].argmax())],observed_cls=NAMES[observed_class],
                            track_id=tid,team=-1,team_conf=0.,conf=float(confidence),
                            x1=float(x1),y1=float(y1),x2=float(x2),y2=float(y2),source='observed'))
                if (frame+1)%100==0 or frame+1==n:
                    print(f'{seq}: {frame+1}/{n}, {len(trackers)} variants, {time.monotonic()-t0:.1f}s',flush=True)
            gt=data.gt(seq)
            for name in configs:
                folder=output/name;folder.mkdir(exist_ok=True)
                pred=pd.DataFrame(rows[name]);pred.to_csv(folder/f'{seq}_people.csv',index=False)
                result=tracking_metrics(pred,gt,n)
                # Team estimation is intentionally absent from this tracker-only trial.
                result={k:v for k,v in result.items() if not k.startswith('team_')}
                result.update(variant=name,seq=seq,frames=n,unique_ids=int(pred.track_id.nunique()))
                metrics.append(result);pd.DataFrame(metrics).to_csv(output/'comparison.csv',index=False)
                print(json.dumps(result),flush=True)
            original=pd.read_csv(source/f'{seq}_people.csv')
            reproduced=pd.DataFrame(rows['baseline'])
            keys=['frame','track_id','cls']
            if not original[keys].equals(reproduced[keys]):
                raise RuntimeError(f'{seq}: cached baseline does not reproduce original IDs/classes')
            provenance.append(dict(seq=seq,raw_sha256=sha256(raw_path),baseline_ids_reproduced=True))
            atomic_json(output/'provenance.json',dict(clips=provenance,ultralytics=ultralytics.__version__,
                scope='development demos only; identical detections; no training',
                reid=encoder.metadata if encoder is not None else None))
    finally:data.close()

if __name__=='__main__':main()
