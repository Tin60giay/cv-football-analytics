"""Exercise exact generated validation/ensemble APIs on two real images, no train."""
from pathlib import Path
import importlib.util
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
PROJECT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('local_archive_data',PROJECT/'src/cvfootball/data.py')
archive=importlib.util.module_from_spec(spec);spec.loader.exec_module(archive)
sys.path.insert(0,str(PROJECT/'kaggle/v7'))
import runner
from cvfootball.ball_specialist import crop_labels,build_p2_config,FourRoleEnsemble
from cvfootball.pipeline import raw_split
from ultralytics import YOLO
out=PROJECT/'outputs/upstream_upgrade_v7/qa/actual_validation';out.mkdir(parents=True,exist_ok=True)
data=archive.SoccerData(PROJECT.parent)
config=dict(imgsz=1280,eval_batch=2,eval_device=0,batch=2,device=0,candidate_conf=.05,nms_iou=.6,workspace=str(PROJECT.parent))
try:
    for kind in ['full','ball']:
        dest=out/kind
        for folder in ['images/val','labels/val']:(dest/folder).mkdir(parents=True,exist_ok=True)
        for frame in [0,75]:
            name=f'SNMOT-151_{frame+1:06d}';g=data.gt('SNMOT-151');g=g[g.frame==frame]
            (dest/'images/val'/f'{name}.jpg').write_bytes(data.image_bytes('SNMOT-151',frame))
            w,h=[int(data.clips['SNMOT-151']['info'][k]) for k in ('imwidth','imheight')]
            lines=[]
            for role in (['ball'] if kind=='ball' else archive.NAMES):
                label=crop_labels(g[g.cls==role][['x1','y1','x2','y2']],(0,0,w,h),min_visible=0.)
                for line in label.splitlines():lines.append(str(0 if kind=='ball' else archive.NAMES.index(role))+line[1:])
            (dest/'labels/val'/f'{name}.txt').write_text('\n'.join(lines))
        names=['ball'] if kind=='ball' else archive.NAMES
        yaml=f'path: {dest.resolve().as_posix()}\ntrain: images/val\nval: images/val\nnames:\n'
        yaml+=''.join(f'  {i}: {n}\n' for i,n in enumerate(names))
        (dest/'data.yaml').write_text(yaml)
    base=YOLO(str(PROJECT/'assets/models/detector_best34.pt'))
    ball=YOLO(str(build_p2_config(out))).load(str(PROJECT/'assets/models/detector_best34.pt'))
    ball.model.names={0:'ball'}
    fake=SimpleNamespace(gt=data.gt,close=lambda:None)
    with patch('cvfootball.pipeline.SoccerData',return_value=fake):
        reference,_,_,_=runner.ball_validation(base,out/'full/data.yaml',config,out/'reference',3)
        candidate,raw,_,_=runner.ball_validation(ball,out/'ball/data.yaml',config,out/'candidate',0)
        assert set(raw.cls)<= {'ball'}
        ensemble=FourRoleEnsemble(base,ball)
        predicted=ensemble.predict([data.image('SNMOT-151',0)],device=0,imgsz=1280,conf=.25,verbose=False)
        assert set(predicted[0].names.values())==set(archive.NAMES)
        for box in predicted[0].boxes.data:
            assert int(box[5]) in range(4)
    summary=dict(reference=reference,candidate=candidate,semantic_mapping_checked=True,ensemble_api_checked=True,
        scope='2 real validation frames; random untrained head; technical check only',training_performed=False)
    archive.atomic_json(out/'technical_validation.json',summary);print(json.dumps(summary,indent=2))
finally:data.close()
