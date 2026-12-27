"""Supplementary all-human MOT and ball-at-threshold diagnostics on three demo clips."""
import base64
import configparser
import csv
import io
from pathlib import Path
import numpy as np
import motmetrics as mm
from scipy.optimize import linear_sum_assignment
from render_helpers import read,save


def ious(a,b):
    a,b=np.asarray(a).reshape(-1,4),np.asarray(b).reshape(-1,4)
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(axis=2)
    areas_a=(a[:,2:]-a[:,:2]).prod(axis=1);areas_b=(b[:,2:]-b[:,:2]).prod(axis=1)
    return inter/np.maximum(areas_a[:,None]+areas_b[None,:]-inter,1e-9)


def compute(root,cfg,name):
    index=read(root/'code/asset_index.json')
    embedded={r['path']:base64.b64decode(r['embedded']) for r in index['files'] if 'embedded' in r}
    accumulators=[];ball_tp=ball_fp=ball_fn=0
    for seq in cfg['videos']:
        source=root/'assets'/seq
        ini=configparser.ConfigParser();ini.read(source/'seqinfo.ini')
        width,height=int(ini['Sequence']['imwidth']),int(ini['Sequence']['imheight'])
        fps=float(ini['Sequence']['framerate'])
        frames=min(int(ini['Sequence']['seqlength']),int(round(fps*cfg['video_seconds'])))
        ini.read_string(embedded[f'assets/{seq}/gameinfo.ini'].decode())
        roles={int(k.split('_')[1]):v.partition(';')[0].strip() for k,v in ini['Sequence'].items() if k.startswith('trackletid_')}
        human_ids={k for k,v in roles.items() if any(x in v for x in ['player','goalkeeper','referee'])}
        ball_ids={k for k,v in roles.items() if 'ball' in v}
        truth_h=[[] for _ in range(frames)];truth_b=[[] for _ in range(frames)]
        for row in csv.reader(io.StringIO(embedded[f'assets/{seq}/gt/gt.txt'].decode())):
            frame,tid=int(row[0])-1,int(row[1])
            if not 0<=frame<frames or float(row[6])<=0:continue
            x,y,w,h=map(float,row[2:6]);box=np.clip([x,y,x+w,y+h],[0,0,0,0],[width,height,width,height])
            if box[2]-box[0]<=1 or box[3]-box[1]<=1:continue
            if tid in human_ids:truth_h[frame].append((tid,box.tolist()))
            elif tid in ball_ids:truth_b[frame].append(box.tolist())
        pred_h=[[] for _ in range(frames)];pred_b=[[] for _ in range(frames)]
        with (root/f'models/{name}/videos/{seq}_detections.csv').open() as f:
            for row in csv.DictReader(f):
                frame=int(row['frame']);box=[float(row[k]) for k in ['x1','y1','x2','y2']]
                if not 0<=frame<frames:continue
                if row['class_name']=='ball':pred_b[frame].append(box)
                else:pred_h[frame].append((int(row['tracker_id']),box))
        acc=mm.MOTAccumulator(auto_id=True)
        for gh,ph,gb,pb in zip(truth_h,pred_h,truth_b,pred_b):
            matrix=ious([r[1] for r in gh],[r[1] for r in ph])
            acc.update([r[0] for r in gh],[r[0] for r in ph],np.where(matrix>=.5,1-matrix,np.nan))
            overlaps=ious(gb,pb);matched=0
            if len(gb) and len(pb):
                rr,cc=linear_sum_assignment(-((overlaps>=.5)*100+overlaps))
                matched=int((overlaps[rr,cc]>=.5).sum())
            ball_tp+=matched;ball_fp+=len(pb)-matched;ball_fn+=len(gb)-matched
        accumulators.append(acc)
    metrics=['idf1','idp','idr','mota','precision','recall','num_switches','num_fragmentations','num_objects','num_predictions']
    result=mm.metrics.create().compute_many(accumulators,names=cfg['videos'],metrics=metrics,generate_overall=True)
    folder=root/f'models/{name}/videos'
    result.to_csv(folder/'tracking_diagnostic.csv')
    save(folder/'tracking_diagnostic.json',{'model':name,'metrics':result.loc['OVERALL'].to_dict(),
        'ball':{'tp':ball_tp,'fp':ball_fp,'fn':ball_fn,'precision':ball_tp/max(1,ball_tp+ball_fp),'recall':ball_tp/max(1,ball_tp+ball_fn)},
        'scope':'motmetrics1.4.0, IoU>=.5, players/GK/ref merged, fixed video thresholds, exact clip frames; GT clipped and boxes<=1px dropped. Ball separate one-to-one matching. Known game8 regression clips; not official SoccerNet HOTA/leaderboard or unseen test.'})
