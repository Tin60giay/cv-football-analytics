from pathlib import Path
import cv2 as cv,numpy as np,zipfile,pandas as pd
p=Path(__file__).resolve().parent
z=zipfile.ZipFile(p.parents[1]/'colab_upload/V8/soccer_v8.zip')
for s in (151,157,163,170,136,139,145):
 d=pd.read_csv(p.parent/f'ablation7/chosen_tracks/SNMOT-{s}_v8.csv.gz')
 a=[]
 for f in range(0,750,15 if s>=151 else 25):
  k=('val' if s>=151 else 'test')+f'/SNMOT-{s}_{f:04d}'
  im=cv.imdecode(np.frombuffer(z.read('main/images/'+k+'.jpg'),np.uint8),1)
  b=z.read('ball/labels/'+k+'.txt').decode().splitlines()
  for r in d[d.frame==f].itertuples():
   if r.team>=0:cv.circle(im,(int((r.x1+r.x2)/2),int(r.y1)-7),6,[(255,200,0),(0,110,255)][r.team],-1)
  if len(b)==1:
   _,x,y,*_=map(float,b[0].split());x=int(x*1920);y=int(y*1080)
   cv.circle(im,(x,y),19,(255,255,255),1)
   l=max(0,min(1440,x-240));t=max(0,min(780,y-190));im=im[t:t+300,l:l+480]
  im=cv.resize(im,(200,125),interpolation=cv.INTER_AREA)
  cv.putText(im,str(len(a))+('?' if len(b)!=1 else ''),(3,18),0,.52,(255,255,255),1)
  a.append(im)
 cv.imwrite(str(p/f'{s}.jpg'),np.vstack([np.hstack(a[i:i+5]) for i in range(0,len(a),5)]))


