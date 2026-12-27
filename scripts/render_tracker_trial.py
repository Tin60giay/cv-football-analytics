"""Assign teams and render a selected cached-detection tracker trial without retraining."""
from pathlib import Path
import argparse
import json
import shutil
import sys
import time

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',required=True)
    parser.add_argument('--trial',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    import cv2
    import numpy as np
    import pandas as pd
    from cvfootball.data import SoccerData,atomic_json,sha256
    from cvfootball.pipeline import jersey_feature,TeamEstimator,draw_overlay,tracking_metrics
    source=Path(args.source);trial=Path(args.trial);output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    config=json.loads((source/'config_local.json').read_text())
    data=SoccerData(PROJECT.parent);report=[]
    try:
        for seq in ['SNMOT-139','SNMOT-136','SNMOT-145']:
            raw=pd.read_csv(source/f'{seq}_raw.csv');byraw=dict(tuple(raw.groupby('frame')))
            pred=pd.read_csv(trial/f'{seq}_people.csv');bypred=dict(tuple(pred.groupby('frame')))
            balls=pd.read_csv(source/f'{seq}_ball_trajectory.csv');byball=dict(tuple(balls.groupby('frame')))
            features=[]
            for frame in range(0,config['team_warmup_frames'],5):
                img=data.image(seq,frame);people=byraw.get(frame,raw.iloc[:0])
                people=people[people.cls!='ball']
                boxes=people[['x1','y1','x2','y2']].to_numpy()
                for j,(_,row) in enumerate(people.iterrows()):
                    if row.cls=='player' and row.conf>=.45:
                        feat=jersey_feature(img,boxes[j],np.delete(boxes,j,axis=0))
                        if feat is not None:features.append(feat)
            team=TeamEstimator(features,config['seed'])
            n=len(balls);fps=float(data.clips[seq]['info']['framerate'])
            h,w=data.image(seq,0).shape[:2]
            writer=cv2.VideoWriter(str(output/f'{seq}_ellipse.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
            if not writer.isOpened():raise RuntimeError('Cannot write video')
            rows=[];t0=time.monotonic()
            try:
                for frame in range(n):
                    img=data.image(seq,frame);pp=bypred.get(frame,pred.iloc[:0])
                    raw_people=byraw.get(frame,raw.iloc[:0]);raw_people=raw_people[raw_people.cls!='ball']
                    observed_boxes=raw_people[['x1','y1','x2','y2']].to_numpy()
                    objects=[]
                    for row in pp.to_dict('records'):
                        box=np.array([row[k] for k in ('x1','y1','x2','y2')])
                        # Remove the person's own raw box, retaining overlapping others.
                        distances=np.abs(observed_boxes-box).sum(axis=1)
                        own=int(distances.argmin()) if len(distances) else None
                        others=np.delete(observed_boxes,own,axis=0) if own is not None else observed_boxes
                        feat=jersey_feature(img,box,others) if row['cls']=='player' else None
                        row['team'],row['team_conf']=team.predict(feat,int(row['track_id']),row['conf']) if row['cls']=='player' else (-1,0.)
                        objects.append(row);rows.append(row)
                    bb=byball.get(frame,balls.iloc[:0]).dropna(subset=['x1','y1','x2','y2']).to_dict('records')
                    drawn=draw_overlay(img,objects,bb,frame);writer.write(drawn)
                    if frame in [254,500]:cv2.imwrite(str(output/f'{seq}_frame{frame}.jpg'),drawn)
                    if (frame+1)%250==0 or frame+1==n:print(f'{seq}: render {frame+1}/{n}, {time.monotonic()-t0:.1f}s',flush=True)
            finally:writer.release()
            final=pd.DataFrame(rows);final.to_csv(output/f'{seq}_people.csv',index=False)
            for suffix in ['raw','ball_trajectory']:shutil.copy2(source/f'{seq}_{suffix}.csv',output/f'{seq}_{suffix}.csv')
            result=dict(seq=seq,variant=trial.name,frames=n,**tracking_metrics(final,data.gt(seq),n))
            report.append(result);pd.DataFrame(report).to_csv(output/'tracking_metrics.csv',index=False)
            print(json.dumps(result),flush=True)
        atomic_json(output/'provenance.json',dict(source=str(source),trial=str(trial),model_changed=False,
            train_performed=False,scope='development demos; candidate tracker comparison',
            people_sha256={seq:sha256(trial/f'{seq}_people.csv') for seq in ['SNMOT-139','SNMOT-136','SNMOT-145']}))
    finally:data.close()

if __name__=='__main__':main()
