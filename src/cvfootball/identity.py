"""Bounded ONNX appearance embeddings; tracking-only, not detector training."""
from pathlib import Path
import json
import time
import cv2
import numpy as np

MODEL_URL='https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-reid.onnx'


def fetch_encoder(path):
    """Download official weights atomically; preserve a successful cached file."""
    import urllib.request
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file() and path.stat().st_size>1024:return path
    staged=path.with_suffix('.onnx.part')
    with urllib.request.urlopen(MODEL_URL,timeout=45) as response,staged.open('wb') as output:
        while True:
            chunk=response.read(1024*1024)
            if not chunk:break
            output.write(chunk)
    staged.replace(path)
    return path


class AppearanceEncoder:
    def __init__(self,path,device=0,batch=16):
        import torch  # Preload matching CUDA/cuDNN libraries before ORT creates its session.
        import onnxruntime as ort
        self.batch=max(1,int(batch));self.size=448
        cuda=str(device)!='cpu'
        options=ort.SessionOptions();options.intra_op_num_threads=2
        providers=[('CUDAExecutionProvider',{'device_id':int(device),'cudnn_conv_algo_search':'HEURISTIC',
                    'gpu_mem_limit':2*1024**3}),'CPUExecutionProvider'] if cuda else ['CPUExecutionProvider']
        self.session=ort.InferenceSession(str(path),sess_options=options,providers=providers)
        if cuda and 'CUDAExecutionProvider' not in self.session.get_providers():
            raise RuntimeError('ReID không có CUDA provider; không âm thầm chạy rất chậm bằng CPU.')
        self.input=self.session.get_inputs()[0].name
        probe=self.session.run(None,{self.input:np.zeros((1,3,self.size,self.size),np.float32)})[0]
        if probe.ndim!=2 or not np.isfinite(probe).all():raise RuntimeError('ReID embedding không hợp lệ')
        self.dimension=probe.shape[1]
        self.metadata=dict(path=str(path),providers=self.session.get_providers(),embedding_dim=self.dimension,
                           imgsz=self.size,batch_cap=self.batch,onnxruntime=ort.__version__)

    def encode(self,img,boxes):
        """RGB float [0,1], same resize convention as Ultralytics external ReID.

        Keep a strict crop-batch cap, even when dozens of candidate people are seen.
        Returns features in original detection order for the tracker's low/high gates.
        """
        h,w=img.shape[:2];features=[]
        for start in range(0,len(boxes),self.batch):
            patches=[]
            for box in boxes[start:start+self.batch]:
                x1,y1,x2,y2=map(int,box[:4]);x1=max(0,min(w-1,x1));y1=max(0,min(h-1,y1))
                x2=max(x1+1,min(w,x2));y2=max(y1+1,min(h,y2))
                patch=cv2.resize(img[y1:y2,x1:x2],(self.size,self.size),interpolation=cv2.INTER_LINEAR)
                patches.append(patch[:,:,::-1].transpose(2,0,1).astype(np.float32)/255.)
            values=self.session.run(None,{self.input:np.ascontiguousarray(patches)})[0]
            values=values/np.maximum(np.linalg.norm(values,axis=1,keepdims=True),1e-9)
            if not np.isfinite(values).all():raise RuntimeError('ReID produced nonfinite embeddings')
            features.append(values)
        return np.concatenate(features,axis=0) if features else np.empty((0,self.dimension),np.float32)


def prepare_reid(config,run):
    """Optional preflight before training; save an explicit failure rather than abort detector training."""
    from .data import atomic_json,sha256
    run=Path(run);marker=run/'reid_preflight.json'
    if marker.exists():return json.loads(marker.read_text())
    result=dict(requested=bool(config.get('with_reid',False)),available=False)
    if result['requested']:
        try:
            path=fetch_encoder(config['reid_model'])
            encoder=AppearanceEncoder(path,config.get('eval_device',0),config.get('reid_batch',16))
            result.update(available=True,sha256=sha256(path),**encoder.metadata);del encoder
        except Exception as error:
            result['error']=f'{type(error).__name__}: {error}'
            print('REID PREFLIGHT FAILED; detector train vẫn chạy, tracking dùng baseline:',result['error'],flush=True)
    atomic_json(marker,result);print('REID PREFLIGHT:',json.dumps(result),flush=True)
    return result


def build_tracker(config):
    from types import SimpleNamespace
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.utils import YAML
    args=SimpleNamespace(**YAML.load(Path(config['workspace'])/'project_GPT/configs/botsort_local.yaml'))
    encoder=None
    run=Path(config['workspace'])/'project_GPT/runs'/config['run_id']
    marker=run/'reid_preflight.json'
    available=json.loads(marker.read_text()).get('available',False) if marker.exists() else False
    args.with_reid=bool(config.get('with_reid',False) and available)
    args.model='auto'  # Features are supplied explicitly; no detector hook or hidden fallback encoder.
    if args.with_reid:
        args.proximity_thresh=config.get('reid_proximity_thresh',.3)
        args.appearance_thresh=config.get('reid_appearance_thresh',.9)
        encoder=AppearanceEncoder(config['reid_model'],config.get('eval_device',0),config.get('reid_batch',16))
    return BOTSORT(args),encoder
