from pathlib import Path
import cv2 as cv,numpy as np,pandas as pd,subprocess,io,zipfile
out=Path(__file__).resolve().parent;root=out.parents[1]
z=zipfile.ZipFile(root/'colab_upload/V8/soccer_v8.zip')
idx={Path(x).stem:x for x in z.namelist() if x.endswith('.jpg') and '/train/' not in x}
p=subprocess.Popen([str(root/'experiments/soccernet_checkpoint_eval/qa_run/bin/ffmpeg.exe'),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1440x1080','-r','25','-i','-','-vcodec','libx264','-threads','4','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'Boxer_comparison.mp4')],stdin=subprocess.PIPE)
colors=[(68,176,255),(252,202,84),(138,242,98)];white=(240,244,246);dark=(30,21,16)
def text(x,y,t,c=white,size=.6):cv.putText(canvas,t,(x,y),cv.FONT_HERSHEY_SIMPLEX,size,c,1,cv.LINE_AA)
def ring(pt,c,r):
 cv.circle(canvas,pt,r,(0,0,0),5,cv.LINE_AA);cv.circle(canvas,pt,r,c,2,cv.LINE_AA)
for s in [151,157,163,170,136,139,145]:
 tracks=[pd.read_csv(out/f'{s}_{k}.csv') for k in ['Boxer base','Boxer new','Both new']]
 people=pd.read_csv(out/f'{s}_CV_Both new.csv.gz').groupby('frame')
 gt=pd.read_csv(io.BytesIO(z.read(f'gt/SNMOT-{s}.csv'))).query("cls=='ball'")
 gt=gt.assign(cx=gt.x+gt.w/2,cy=gt.y+gt.h/2).sort_values(['frame','gt_id']).drop_duplicates('frame').set_index('frame')[['cx','cy']].reindex(range(750))
 centre=gt.interpolate().bfill().rolling(7,center=True,min_periods=1).mean()
 for f in range(300,400):
  img=cv.imdecode(np.frombuffer(z.read(idx[f'SNMOT-{s}_{f:04d}']),np.uint8),1)
  canvas=np.full((1080,1440,3),dark,np.uint8)
  canvas[44:854]=cv.resize(img,(1440,810))
  text(18,29,'V8  /  C+V      +      BOXER FUSION',colors[2]);text(592,29,f'SNMOT-{s}    /    {f:03d}');text(995,29,'WHITE CROSS = GT    /    ZOOM 2x',white,.55)
  for a in people.get_group(f).dropna(subset=['x1']).itertuples():
   pt=(int((a.x1+a.x2)*.375),int(a.y2*.75)+44)
   color={0:(12,212,255),1:(255,148,73)}.get(a.team,white)
   for c,w in [((15,13,10),5),(color,2)]:cv.ellipse(canvas,pt,(14,5),0,0,360,c,w,cv.LINE_AA)
  x,y=centre.loc[f];x=int(np.clip(x-118,0,1684));y=int(np.clip(y-42,0,996))
  crop=cv.resize(img[y:y+84,x:x+236],(472,168))
  for i,(t,name,col) in enumerate(zip(tracks,['Boxer base','Boxer + motion','V8 + Boxer + motion'],colors)):
   l=480*i+4;canvas[898:1066,l:l+472]=crop
   a=t.loc[f];status='MISS' if pd.isna(a.x) else ('INTERP' if a.interpolated else 'DETECT')
   text(l+8,883,name,col,.65);text(l+378,882,status,white,.52)
   if pd.notna(a.x):
    if i==2:ring((int(a.x*.75),44+int(a.y*.75)),col,13)
    if x+11<a.x<x+225 and y+11<a.y<y+73:ring((l+int(2*(a.x-x)),898+int(2*(a.y-y))),col,21)
    else:text(l+270,882,'OFF CROP',white,.48)
   if pd.notna(gt.loc[f].cx):
    pt=(l+int(2*(gt.loc[f].cx-x)),898+int(2*(gt.loc[f].cy-y)))
    for c,w in [((0,0,0),3),(white,1)]:cv.drawMarker(canvas,pt,c,cv.MARKER_CROSS,14,w,cv.LINE_AA)
  p.stdin.write(canvas.tobytes())
p.stdin.close();assert p.wait()==0

