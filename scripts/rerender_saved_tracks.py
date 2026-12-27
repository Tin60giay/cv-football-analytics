"""Render saved track/team CSV with clearer labels. Never calls a detector or tracker."""
from pathlib import Path
import argparse
import json
import shutil
import sys
import time

PROJECT=Path(__file__).resolve().parents[1];ROOT=PROJECT.parent
sys.path.insert(0,str(PROJECT/'src'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--preview-only',action='store_true')
    args=parser.parse_args()
    import cv2
    import pandas as pd
    from cvfootball.data import SoccerData,atomic_json,sha256
    from cvfootball.pipeline import draw_overlay
    source=Path(args.source).resolve();output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=True)
    data=SoccerData(ROOT);records=[];gray_causes=[]
    try:
        for seq in ['SNMOT-139','SNMOT-136','SNMOT-145']:
            pp=source/f'{seq}_people.csv';bb=source/f'{seq}_ball_trajectory.csv'
            people=pd.read_csv(pp);balls=pd.read_csv(bb)
            pg=dict(tuple(people.groupby('frame')));bg=dict(tuple(balls.groupby('frame')))
            gray=people[(people.cls=='player')&(people.team==-1)&(people.frame>=100)]
            gray_causes.append(dict(clip=seq,gray_rows_after_frame100=len(gray),
                insufficient_votes=int((gray.team_conf==0).sum()),contradictory_votes=int((gray.team_conf>0).sum())))
            def render(frame):
                p=pg[frame].to_dict('records') if frame in pg else []
                b=bg[frame].dropna(subset=['x1','y1','x2','y2']).to_dict('records') if frame in bg else []
                return draw_overlay(data.image(seq,frame),p,b,frame)
            preview=render(254)
            cv2.imwrite(str(output/f'{seq}_ids_frame254.jpg'),preview,[cv2.IMWRITE_JPEG_QUALITY,95])
            if args.preview_only:continue
            count=len(balls);fps=float(data.clips[seq]['info']['framerate']);h,w=preview.shape[:2]
            video=output/f'{seq}_ellipse.mp4'
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
            if not writer.isOpened():raise RuntimeError(f'Cannot write {video}')
            t0=time.monotonic()
            try:
                for frame in range(count):
                    writer.write(render(frame))
                    if (frame+1)%100==0 or frame+1==count:
                        print(f'{seq}: render {frame+1}/{count} · {time.monotonic()-t0:.1f}s',flush=True)
            finally:writer.release()
            # Identical inference CSVs accompany the rendering revision.
            for path in (pp,bb,source/f'{seq}_raw.csv'):
                if path.exists():shutil.copy2(path,output/path.name)
            records.append(dict(clip=seq,frames=count,fps=fps,people_csv_sha256=sha256(pp),
                                change='plain ID numbers above head, no label boxes/borders/connectors; same tracks/teams/ball'))
    finally:data.close()
    atomic_json(output/'gray_team_reasons.json',gray_causes)
    atomic_json(output/'render_revision.json',records)
    for name in ['tracking_metrics.csv','provenance.json','config_local.json']:
        if (source/name).exists():shutil.copy2(source/name,output/name)
    print(json.dumps(gray_causes,indent=2),flush=True)
    print('READY:',output,flush=True)


if __name__=='__main__':main()
