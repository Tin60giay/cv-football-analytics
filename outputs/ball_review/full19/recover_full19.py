from google.colab import drive
from pathlib import Path
if not Path('/content/drive/MyDrive/CVFootball_V8/full19').is_dir():drive.mount('/content/drive')
from pathlib import Path
import zipfile,torch,numpy as np,pandas as pd,io,json,shutil,sys,subprocess,importlib.util
drive19=Path('/content/drive/MyDrive/CVFootball_V8/full19');assert drive19.is_dir()
if not importlib.util.find_spec('ultralytics'):subprocess.check_call([sys.executable,'-m','pip','install','-q','ultralytics==8.4.174'])
if not zipfile.is_zipfile('/content/eval19.zip'):shutil.copyfile('/content/drive/MyDrive/soccer_v8.zip','/content/eval19.zip')
z19=zipfile.ZipFile('/content/eval19.zip');print('ZIP OK',len(z19.namelist()),flush=True)
clips19=[151,157,163,170,136,139,145]
urls19=['SNopt','SN','ISSIA','Boxer','Jolif','Box2','Y9']
if not (drive19/'ISSIA.json').exists():
 import cv2,requests,hashlib,inspect,collections,concurrent.futures,time
 from ultralytics import YOLO
 from ultralytics.utils import IterableSimpleNamespace,LOGGER
 from ultralytics.nn import tasks,modules
 from ultralytics.nn.modules import block,head,conv
 from torch import nn
 clips19=[151,157,163,170,136,139,145]
 urls19=['SNopt','SN','ISSIA','Boxer','Jolif','Box2','Y9']
 allowed=[IterableSimpleNamespace,tasks.DetectionModel,collections.OrderedDict]+[x for lib in [nn,modules,block,head,conv] for x in vars(lib).values() if inspect.isclass(x) and issubclass(x,nn.Module) and x.__module__.startswith(('torch.nn.modules.','ultralytics.nn.modules.'))]
 w=Path('/content/issia.pt')
 if not w.exists():
  r=requests.get('https://github.com/mguti97/SoccerNet-v3D/releases/download/v1.0.0/yolo-issia-ball-opt.pt',timeout=100);r.raise_for_status();w.write_bytes(r.content)
 assert hashlib.sha256(w.read_bytes()).hexdigest()=='3842f3823613d5df9c3877f6e005049fc67bd2a14f56fd78b96766e43de9589e'
 from ultralytics.utils.loss import DFLoss,BboxLoss,v8DetectionLoss
 from ultralytics.utils.tal import TaskAlignedAssigner
 allowed.extend([DFLoss,BboxLoss,v8DetectionLoss,TaskAlignedAssigner])
 with torch.serialization.safe_globals(allowed):
  print('unknown',torch.serialization.get_unsafe_globals_in_checkpoint(w),flush=True)
  ckpt=torch.load(w,map_location='cpu',weights_only=True)
 net=(ckpt.get('ema') or ckpt['model']).float().eval();net.args={};net.task='detect';print(net.names)
 if not (drive19/'ISSIA.json').exists():
  assert net.names[0]=='ball'
  LOGGER.setLevel(40);cv2.setNumThreads(1);torch.set_num_threads(2)
  m=YOLO('yolo11n.yaml');m.model=net;m.overrides={'task':'detect'}
  idx={Path(x).stem:x for x in z19.namelist() if x.endswith('.jpg') and '/train/' not in x}
  def read19(pair):
   s,f=pair;return cv2.imdecode(np.frombuffer(z19.read(idx[f'SNMOT-{s}_{f:04d}']),np.uint8),1)
  rows=[];start=time.time();keys=[(s,f) for s in clips19 for f in range(750)]
  with concurrent.futures.ThreadPoolExecutor(4) as pool:
   for i in range(0,5250,16):
    batch=keys[i:i+16];ims=list(pool.map(read19,batch))
    rr=m.predict(ims,imgsz=1280,rect=True,device=0,half=True,classes=[0],conf=.025,max_det=20,verbose=False)
    assert len(rr)==len(batch)
    for (s,f),r in zip(batch,rr):
     for a,b,c,d,h,l in r.boxes.data.cpu().tolist():rows.append([s,f,a,b,c,d,h])
    if i%800==0:print(i+len(batch),len(rows),round(time.time()-start,1),flush=True)
  (drive19/'ISSIA.json').write_text(json.dumps(rows));print('Saved ISSIA',len(rows))
import collections,io,json,numpy as np,pandas as pd
truth={}
for s in clips19:
 a=pd.read_csv(io.BytesIO(z19.read(f'gt/SNMOT-{s}.csv')));a=a[a.cls=='ball']
 for f,b in a.groupby('frame'):truth[s,int(f)]=b[['x1','y1','x2','y2']].to_numpy(float)
assert sum(map(len,truth.values()))==4990
results=[]
def evaluate(k):
 groups=collections.defaultdict(list);rec=[];start=len(results)
 for s,f,*r in json.loads((drive19/(k+'.json')).read_text()):groups[s,f].append(r)
 for pair,rr in groups.items():
  gt=truth.get(pair,np.empty((0,4)));taken=set();kept=[]
  for r in sorted(rr,key=lambda x:-x[4]):
   b=np.array(r[:4]);area=lambda x:np.maximum(0,x[...,2:]-x[...,:2]).prod(-1)
   def iou(a):
    it=np.maximum(0,np.minimum(a[:,2:],b[2:])-np.maximum(a[:,:2],b[:2])).prod(1);return it/(area(b)+area(a)-it+1e-9)
   if k=='RF' and kept and iou(np.array(kept)[:,:4]).max()>.5:continue
   kept.append(r);v=iou(gt);hit=False
   for j in np.argsort(-v):
    if v[j]>=.5 and j not in taken:taken.add(j);hit=True;break
   rec.append((r[4],hit))
  groups[pair]=kept
 h=np.array(sorted(rec,key=lambda x:-x[0]))[:,1].cumsum();p=h/np.arange(1,len(h)+1);ap=100*np.mean([p[h/4990>=t].max(initial=0) for t in np.linspace(0,1,101)])
 for s in clips19:
  seq=[];g=[]
  for f in range(750):
   a=np.array(groups[s,f][:5]).reshape(-1,5);seq.append(((a[:,:2]+a[:,2:4])/2,a[:,4]));gt=truth.get((s,f),np.empty((0,4)));g.append((gt[:,:2]+gt[:,2:])/2)
  for thr in [0,.05,.12]:
   track=np.full((750,2),np.nan);prev=np.empty((0,2));score=np.zeros(1);back=[]
   for f,(xy,conf) in enumerate(seq):
    if not thr:
     if len(conf) and conf[0]>=.12:track[f]=xy[0]
     continue
    cost=np.zeros((len(prev)+1,len(xy)+1));cost[:-1,:-1]=np.minimum(4,np.linalg.norm(prev[:,None]-xy[None,:],axis=2)/65);cost[-1,:-1]=cost[:-1,-1]=.55
    opts=score[:,None]-cost;back.append(opts.argmax(0));score=opts.max(0)+np.r_[np.log(conf/thr),0.];prev=xy
   if thr:
    j=score.argmax()
    for f in reversed(range(750)):
     if j<len(seq[f][0]):track[f]=seq[f][0][j]
     j=back[f][j]
    ids=np.flatnonzero(np.isfinite(track[:,0]))
    for i,j in zip(ids,ids[1:]):
     if 1<j-i<=7 and np.linalg.norm(track[j]-track[i])<40*(j-i):track[i:j+1]=np.linspace(track[i],track[j],j-i+1)
   d=np.array([np.linalg.norm(b-x,axis=1).min(initial=np.inf) for b,x in zip(g,track)])
   results.append([k,s,9 if s>=151 else 8,thr,sum(map(len,g)),np.isfinite(track[:,0]).sum(),(d<=4).sum(),(d<=8).sum(),(d<=12).sum(),ap])
def summary(df):
 t=df.groupby(['model','mode'],sort=False)[['gt','pred','hit8']].sum();return (200*t['hit8']/(t['pred']+t['gt'])).unstack().round(2)
for k in ['P2','V8',*urls19,'RF']:
 if not (drive19/(k+'.json')).exists():print('missing',k);continue
 evaluate(k);df=pd.DataFrame(results,columns='model clip game mode gt pred hit4 hit8 hit12 AP50'.split());df.to_csv(drive19/'results_full.csv',index=False);print(k,round(results[-1][-1],2),*summary(df).loc[k].tolist(),flush=True)
for gm in [9,8]:print(gm,summary(df[df.game==gm]).to_string())