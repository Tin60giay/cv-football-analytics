from pathlib import Path
import cv2 as cv,numpy as np,pandas as pd,subprocess,io,zipfile
out=Path(__file__).resolve().parent;root=out.parents[1]
z=zipfile.ZipFile(root/'colab_upload/V8/soccer_v8.zip')
idx={Path(x).stem:x for x in z.namelist() if x.endswith('.jpg') and '/train/' not in x}
p=subprocess.Popen([str(root/'experiments/soccernet_checkpoint_eval/qa_run/bin/ffmpeg.exe'),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1440x960','-r','25','-i','-','-vcodec','libx264','-threads','4','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'round2.mp4')],stdin=subprocess.PIPE)
colors=[(73,184,255),(105,240,146),(243,195,90)];white=(245,244,241);dark=(32,22,17)
def text(x,y,t,c=white,size=.6):cv.putText(canvas,t,(x,y),cv.FONT_HERSHEY_SIMPLEX,size,c,1,cv.LINE_AA)
def ring(pt,c,r):
 cv.circle(canvas,pt,r,(0,0,0),4,cv.LINE_AA);cv.circle(canvas,pt,r,c,2,cv.LINE_AA)
d=pd.read_csv(out/'clips.csv');d['f1']=200*d.hit/(d.pred+d['gt']);tab=d.pivot(index='clip',columns='code',values='f1')
windows=[]
for s in [170,136,163,157,139,145,151]:
 tracks=np.load(out/f'{s}.npz');codes=['base','KIB','KI']
 gt=pd.read_csv(io.BytesIO(z.read(f'gt/SNMOT-{s}.csv'))).query("cls=='ball'")
 gt=gt.assign(cx=gt.x+gt.w/2,cy=gt.y+gt.h/2);pts=gt[['cx','cy']].values;fr=gt.frame.values
 def hits(k):
    mask=np.zeros(750,bool);mask[fr[np.linalg.norm(pts-tracks[k][fr,:2],axis=1)<=8]]=True;return mask
 a,b=hits('base'),hits('KIB')
 change=(a!=b).astype(float)+.3*(np.isfinite(tracks['KIB'][:,0])!=np.isfinite(tracks['base'][:,0]))
 start=int(np.argmax(np.convolve(change,np.ones(125),'valid')))
 windows.append((s,start,start+124))
 centre=gt.sort_values(['frame','gt_id']).drop_duplicates('frame').set_index('frame')[['cx','cy']].reindex(range(750)).interpolate().bfill().rolling(7,center=True,min_periods=1).mean()
 for f in range(start,start+125):
  img=cv.imdecode(np.frombuffer(z.read(idx[f'SNMOT-{s}_{f:04d}']),np.uint8),1)
  canvas=np.full((960,1440,3),dark,np.uint8);canvas[48:624,0:1024]=cv.resize(img,(1024,576))
  text(16,32,'CV FOOTBALL    /    BALL TRACKING     +     ROUND 02',white,.74);text(1050,32,f'SNMOT-{s}     FRAME  {f:03d}',white,.7)
  text(1050,91,'F1 @ 8 px   /   FULL CLIP',white,.72)
  text(1050,346,'K    Kalman + RTS');text(1050,382,'I     Adaptive interpolation');text(1050,418,'B    Active ball selection')
  text(1050,493,'White cross = annotation');text(1050,532,'Zoom follows reference');text(1050,571,'Full field shows KIB',colors[1])
  x,y=centre.loc[f];x=int(np.clip(x-118,0,1684));y=int(np.clip(y-66,0,948))
  crop=cv.resize(img[y:y+132,x:x+236],(472,264))
  for i,(k,name,col) in enumerate(zip(codes,['Current  /  V8 + Boxer','Round 2  /  KIB','Control  /  KI'],colors)):
   l=480*i+4;canvas[678:942,l:l+472]=crop;u,v,inter=tracks[k][f]
   status='MISS' if np.isnan(u) else ('INTERP' if inter else 'DETECT')
   text(1050,155+i*58,['Current','KIB','KI'][i],col,.8);text(1290,155+i*58,f'{tab.loc[s,k]:.2f}%',col,.8)
   text(l+8,659,name,col,.65);text(l+380,659,status,white,.5)
   if np.isfinite(u):
    if i==1:ring((int(u*1024/1920),48+int(v*1024/1920)),col,12)
    if x+11<u<x+225 and y+11<v<y+121:ring((l+int(2*(u-x)),678+int(2*(v-y))),col,20)
    else:text(l+271,659,'OFF CROP',white,.48)
   for gx,gy in pts[fr==f]:
    if x+5<gx<x+231 and y+5<gy<y+127:
     for c,w in [((0,0,0),3),(white,1)]:cv.drawMarker(canvas,(l+int(2*(gx-x)),678+int(2*(gy-y))),c,cv.MARKER_CROSS,14,w,cv.LINE_AA)
  canvas[952:956,:int(1440*(f-start+1)/125)]=colors[1];p.stdin.write(canvas.tobytes())
p.stdin.close();assert p.wait()==0
pd.DataFrame(windows,columns=['clip','start','end']).to_csv(out/'windows.csv',index=False)
