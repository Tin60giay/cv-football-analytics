"""Local inference/evaluation of a downloaded best model. No training entry point."""
from pathlib import Path
import argparse
from datetime import datetime
import json
import os
import sys
import traceback
from zoneinfo import ZoneInfo

PROJECT=Path(__file__).resolve().parents[1]
WORKSPACE=PROJECT.parent
sys.path.insert(0,str(PROJECT/'src'))
os.environ.setdefault('YOLO_AUTOINSTALL','False')
os.environ.setdefault('MPLBACKEND','Agg')


def verify_video(path, expected):
    import cv2
    capture=cv2.VideoCapture(str(path))
    if not capture.isOpened():raise RuntimeError(f'Cannot open completed video {path}')
    try:
        frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps=float(capture.get(cv2.CAP_PROP_FPS))
        for index in (0,expected//2,expected-1):
            capture.set(cv2.CAP_PROP_POS_FRAMES,index)
            success,frame=capture.read()
            if not success or frame is None:raise RuntimeError(f'Cannot decode {path} frame {index}')
        if frames!=expected:raise RuntimeError(f'Incomplete video: {frames}/{expected}')
        return dict(file=str(path),frames=frames,fps=fps,bytes=path.stat().st_size)
    finally:capture.release()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--downloaded-run',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    source=Path(args.downloaded_run).resolve();output=Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    from cvfootball.data import SoccerData, NAMES, prepare_dataset, atomic_json, sha256
    from cvfootball.pipeline import raw_split, threshold_report, demo_clip
    import torch
    from ultralytics import YOLO
    import pandas as pd
    if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU is unavailable')
    config=json.loads((source/'config.json').read_text(encoding='utf-8'))
    config.update(workspace=str(WORKSPACE),device=0,batch=1,workers=0,eval_batch=1,
                  demo_frames=750,progress_seconds=10)
    weights=source/'train/weights/best.pt'
    summary=json.loads((source/'training_summary.json').read_text(encoding='utf-8'))
    actual_sha=sha256(weights)
    if actual_sha!=summary['best_sha256']:
        raise RuntimeError('best.pt does not match the downloaded training summary SHA256')
    atomic_json(output/'config_local.json',config)
    atomic_json(output/'provenance.json',dict(source_run=str(source),model=str(weights),sha256=actual_sha,
        trained_epochs=summary['epochs_done'],inference_only=True,device=torch.cuda.get_device_name(0)))
    def status(**values):
        state.update(values);state['updated_at']=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat()
        atomic_json(output/'status.json',state)
    state=dict(pid=os.getpid(),state='preparing',model=str(weights))
    status()
    print('Model:',weights,'| SHA256:',actual_sha,'| GPU:',torch.cuda.get_device_name(0),flush=True)
    try:
        model=YOLO(str(weights))
        if [model.names[i] for i in sorted(model.names)]!=NAMES:
            raise RuntimeError(f'Model class mapping does not match the four-role pipeline: {model.names}')
        print('Class mapping:',model.names,flush=True)
        # Reuse the original validation split for selecting ball threshold; no test GT enters inference.
        yaml,manifest=prepare_dataset(config)
        atomic_json(output/'dataset_manifest.json',manifest)
        status(state='validation_thresholds')
        validation=output/'validation';validation.mkdir(exist_ok=True)
        if (validation/'selected_thresholds.json').exists():
            thresholds=json.loads((validation/'selected_thresholds.json').read_text())['values']
        else:
            raw,gt=raw_split(model,yaml.parent,'val',config,validation)
            thresholds=threshold_report(raw,gt,validation)
        print('VAL-selected thresholds:',thresholds,flush=True)
        data=SoccerData(WORKSPACE)
        rows=[];videos=[]
        try:
            for seq in config['demo_clips']:
                status(state='predicting',clip=seq)
                print('BEGIN',seq,'750 frames',flush=True)
                result=demo_clip(model,data,seq,config,output,thresholds)
                result['model']='downloaded_best_epoch34'
                rows.append(result)
                videos.append(verify_video(output/f'{seq}_ellipse.mp4',result['frames']))
                pd.DataFrame(rows).to_csv(output/'tracking_metrics.csv',index=False)
                atomic_json(output/'videos.json',videos)
                print('COMPLETE',seq,json.dumps(result),flush=True)
        finally:data.close()
        status(state='completed',videos=videos)
        print('ALL VIDEOS READY:',output,flush=True)
    except Exception as error:
        status(state='failed',error=str(error))
        (output/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise


if __name__=='__main__':main()
