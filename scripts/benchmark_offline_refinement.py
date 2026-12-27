"""Evaluate fixed GTA-style candidates on a broader VAL portfolio, then regression demos."""
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT/'src'))

def main():
    from ultralytics import YOLO
    from cvfootball.data import SoccerData,atomic_json,sha256
    from cvfootball.pipeline import demo_clip,tracking_metrics
    from cvfootball.offline_refinement import SportsEncoder,tracklet_features,connect_tracklets,aggregate_teams
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['val','regression'],default='val')
    args=parser.parse_args()
    config=json.loads((PROJECT/'outputs/best_epoch34_videos_20261013/config_local.json').read_text())
    config.update(batch=2,workers=0,device=0,demo_frames=750)
    root=PROJECT/'outputs/upstream_upgrade_v7';root.mkdir(exist_ok=True)
    baseline=root/'baseline';baseline.mkdir(exist_ok=True)
    data=SoccerData(PROJECT.parent)
    try:
        all_val=sorted(q for q,m in data.clips.items() if str(m['game'])=='9')
        val=[all_val[i] for i in np.linspace(0,len(all_val)-1,4,dtype=int)]
        print('VAL portfolio:',val,'| all val clips:',len(all_val),flush=True)
        sequences=val if args.stage=='val' else ['SNMOT-139','SNMOT-136','SNMOT-145']
        encoder=SportsEncoder(PROJECT/'assets/models/osnet_sportsmot_state.pt')
        model=None;results=[]
        profiles={'conservative':dict(max_cosine_distance=.15,max_gap=75,spatial_factor=.10),
                  'moderate':dict(max_cosine_distance=.25,max_gap=100,spatial_factor=.12)}
        if args.stage=='regression':
            chosen=json.loads((root/'selection.json').read_text());profiles=chosen['profiles_to_report']
        for seq in sequences:
            source=baseline
            if args.stage=='regression':source=PROJECT/'outputs/best_epoch34_videos_20261013'
            path=source/f'{seq}_people.csv'
            if not path.exists():
                if model is None:model=YOLO(str(PROJECT/'assets/models/detector_best34.pt'))
                print('Preparing full-frame baseline:',seq,flush=True)
                result=demo_clip(model,data,seq,config,baseline,{'ball':.3})
                atomic_json(baseline/f'{seq}_metrics.json',result)
            people=pd.read_csv(path);gt=data.gt(seq);n=750
            b=tracking_metrics(people,gt,n);b.update(seq=seq,profile='baseline')
            results.append(b)
            t0=time.monotonic();print('Extract sparse sports embeddings:',seq,flush=True)
            indices,features,jerseys=tracklet_features(data,seq,people,encoder,root/'feature_cache')
            print('Features:',len(indices),'| seconds:',round(time.monotonic()-t0,1),flush=True)
            for name,params in profiles.items():
                refined,links=connect_tracklets(people,indices,features,**params)
                refined=aggregate_teams(refined,indices,jerseys)
                folder=root/name;folder.mkdir(exist_ok=True)
                refined.to_csv(folder/f'{seq}_people.csv',index=False)
                atomic_json(folder/f'{seq}_links.json',links)
                r=tracking_metrics(refined,gt,n);r.update(seq=seq,profile=name,merges=len(links))
                results.append(r);print(json.dumps(r),flush=True)
            pd.DataFrame(results).to_csv(root/f'{args.stage}_comparison.csv',index=False)
        if args.stage=='val':
            table=pd.DataFrame(results);base=table[table.profile=='baseline'].set_index('seq')
            passing=[]
            for name in profiles:
                candidate=table[table.profile==name].set_index('seq').loc[base.index]
                good=(candidate.idf1.mean()>=base.idf1.mean()+.01 and
                      (candidate.idf1>=base.idf1-.02).all() and
                      candidate.num_switches.sum()<=base.num_switches.sum() and
                      (candidate.num_switches<=base.num_switches+1).all() and
                      candidate.team_accuracy_matched.mean()>=base.team_accuracy_matched.mean()-.01)
                if good:passing.append((float(candidate.idf1.mean()),name))
            selected=max(passing)[1] if passing else None
            atomic_json(root/'selection.json',dict(selected=selected,validation_clips=val,profiles=profiles,
                profiles_to_report={selected:profiles[selected]} if selected else profiles,
                criterion='VAL mean IDF1 +.01; no clip >.02 IDF1 loss; IDSW total not worse, no clip >+1; team accuracy not worse by .01',
                encoder=encoder.metadata,regression_not_used_for_selection=True))
            print('SELECTED:',selected,flush=True)
    finally:data.close()

if __name__=='__main__':main()
