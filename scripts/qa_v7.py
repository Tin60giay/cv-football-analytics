"""Real archive-to-label preparation and CUDA P2 inference; deliberately no training."""
from pathlib import Path
import json
import sys
import tempfile
import numpy as np
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT/'src'))
from cvfootball.data import SoccerData,atomic_json
from cvfootball.ball_specialist import build_p2_config,prepare_ball_dataset,crop_labels
from ultralytics import YOLO
import torch

out=PROJECT/'outputs/upstream_upgrade_v7/qa';out.mkdir(exist_ok=True)
data=SoccerData(PROJECT.parent)
try:
    config=dict(train_games=['4','6'],val_games=['9'],regression_games=['8'],seed=42,train_step=10,val_step=15,regression_step=25)
    yaml,manifest=prepare_ball_dataset(data,config,out/'ball_dataset',smoke=True)
    assert all(r['split']=='train' for r in manifest['records'] if r['kind']!='full')
    assert set(data.clips[r['seq']]['game'] for r in manifest['records'] if r['split']=='train')=={'4','6'}
    # Verify full-frame labels against original visible clipped GT, incl negative frames.
    for r in manifest['records']:
        if r['kind']!='full':continue
        m=data.clips[r['seq']];w,h=[int(m['info'][k]) for k in ('imwidth','imheight')]
        g=data.gt(r['seq']);g=g[(g.frame==r['frame'])&(g.cls=='ball')]
        want=crop_labels(g[['x1','y1','x2','y2']],(0,0,w,h),min_visible=0.)
        actual=(yaml.parent/'labels'/r['split']/f"{r['seq']}_{r['frame']+1:06d}.txt").read_text()
        assert actual==want
    architecture=build_p2_config(out)
    model=YOLO(str(architecture)).load(str(PROJECT/'assets/models/detector_best34.pt'))
    assert model.model.stride.tolist()==[4.,8.,16.,32.]
    assert model.model.model[-1].nc==1
    torch.cuda.reset_peak_memory_stats()
    results=model.predict([data.image('SNMOT-139',0)],device=0,imgsz=1280,conf=.25,quantize=16,verbose=False)
    assert all(torch.isfinite(r.boxes.data).all() for r in results)
    summary=dict(prepared_counts=manifest['counts'],full_frame_labels_checked=sum(r['kind']=='full' for r in manifest['records']),
        train_crops_checked=sum(r['kind']!='full' for r in manifest['records']),stride=model.model.stride.tolist(),
        cuda_inference=True,training_performed=False,peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
        inference_note='Random new P2/Detect heads: technical check only, no AP claim')
    atomic_json(out/'technical_checks.json',summary);print(json.dumps(summary,indent=2))
finally:data.close()
