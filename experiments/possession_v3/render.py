from possession import people as auto_people,clips,dest as p,np,pd,Path
import sys
sys.path.insert(0,'outputs/possession3')
from study import tracks,kits
old=Path('outputs/possession3')
import cv2 as cv,zipfile,subprocess
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
root=p.parents[1];ff=str(root/'experiments/soccernet_checkpoint_eval/qa_run/bin/ffmpeg.exe')
z=zipfile.ZipFile(root/'colab_upload/V8/soccer_v8.zip')
idx={Path(x).stem:x for x in z.namelist() if x.endswith('.jpg') and '/train/' not in x}
cv.setNumThreads(1)
dark=(31,22,16);white=(250,250,250);grey=(191,177,158);mint=(136,245,132);gold=(48,212,255)
cols=[(255,199,45),(61,132,255),grey]
@lru_cache(None)
def font(sz):return ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',sz)
@lru_cache(4096)
def label(s,c,sz):
 im=Image.new('RGB',(int(font(sz).getlength(s))+4,sz+10),dark)
 ImageDraw.Draw(im).text((1,1),s,font=font(sz),fill=c,anchor='lt')
 return np.asarray(im)
def txt(x,y,s,c=white,sz=20):
 a=label(s,c,sz);h,w=a.shape[:2];img[y:y+h,x:x+w]=a
msg={'brief':'Chạm ngắn','lost':'Mất dấu','free':'Chưa rõ','smooth':'Suy luận','carry':'Giữ bóng','pass':'Chuyền','duel':'Tranh chấp','unassigned':'Chưa rõ đội','fast':'Bóng nhanh','control':'Giữ bóng'}
msg.update(restart='Chờ đá lại?',boundary='Nghi ngoài sân',multiple='Nhiều bóng?')
dest=p/'Compare_V2_V3.mp4'
proc=subprocess.Popen([ff,'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x720','-r','25','-i','-','-an','-c:v','libx264','-threads','6','-crf','18','-preset','superfast','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)
img=np.empty((720,1920,3),np.uint8)
for s in clips:
 people=tracks(s);auto=auto_people(s);v1=pd.read_csv(old/f'{s}.csv');v2=pd.read_csv(p/f'{s}.csv')
 for a,b in zip(v1.itertuples(),v2.itertuples()):
  f=a.frame;img[:]=dark
  pic=cv.imdecode(np.frombuffer(z.read(idx[f'SNMOT-{s}_{f:04d}']),np.uint8),cv.IMREAD_REDUCED_COLOR_2)
  assert pic.shape==(540,960,3)
  for j,r in enumerate([a,b]):
   l=j*960;im=img[52:592,l:l+960];im[:]=pic
   txt(l+20,13,['V2    /    Thủ môn thủ công','V3    /    Tự động'][j],mint if j else white,23)
   txt(l+402,16,f'SNMOT  {s}      •      {f/25:05.2f} s      /      30 s',grey,18)
   txt(l+795,15,f'Khung  {f:03d}',white,18)
   for q in (auto if j else people).get(f,[]):
    if q.cls not in ('player','goalkeeper'):continue
    team=kits[s].get(q.track_id,q.team) if not j and q.cls=='goalkeeper' else q.team
    x=int((q.x1+q.x2)/4);y=int(q.y2/2);hold=q.track_id==r.holder
    for c,w in [(dark,5 if hold else 4),(mint if hold else cols[team],3 if hold else 2)]:cv.ellipse(im,(x,y),(16,6) if hold else (10,3),0,0,360,c,w,cv.LINE_AA)
    if hold:
     ty=max(35,int(q.y1/2)-3)
     tri=np.int32([[x-8,ty-10],[x+8,ty-10],[x,ty]])
     cv.fillConvexPoly(im,tri,mint);cv.polylines(im,[tri],True,dark,1)
     cv.rectangle(im,(x-23,ty-32),(x+23,ty-11),dark,-1);cv.putText(im,'#'+str(q.track_id),(x-21,ty-16),0,.46,mint,1,cv.LINE_AA)
   if np.isfinite(r.ball_x):
    for c,w in [(dark,4),((252,146,233) if r.interpolated else white,2)]:cv.circle(im,(int(r.ball_x/2),int(r.ball_y/2)),10,c,w,cv.LINE_AA)
   total=r.t0+r.t1;pc=round(1000*r.t0/total) if total else 0
   txt(l+20,608,'A   '+(f'{pc/10:.1f}%' if total else '—'),cols[0],24)
   txt(l+385,608,'B   '+(f'{(1000-pc)/10:.1f}%' if total else '—'),cols[1],24)
   img[645:653,l+20:l+520]=grey
   if total:
    cut=l+20+round(pc/2);img[645:653,l+20:cut]=cols[0];img[645:653,cut:l+520]=cols[1]
   txt(l+20,672,f'Trên thời gian gán đội   {total/25:.1f} s    •    Độ phủ   {100*total/(f+1):.1f}%',grey,18)
   txt(l+565,608,(['A   /   ','B   /   ',''][r.team])+msg[r.state]+(f'   #{int(r.holder)}' if pd.notna(r.holder) else ''),gold if r.state=='duel' else white,23)
   if j and r.multi:txt(l+565,662,'Nhiều ứng viên bóng',gold,18)
   elif j and r.state in ('boundary','restart'):txt(l+565,662,'Tạm ngưng gán đội',gold,18)
   else:txt(l+565,662,'Khác trạng thái đội' if (a.team,a.state=='duel')!=(b.team,b.state=='duel') else 'Cùng trạng thái đội',mint if a.team!=b.team else grey,18)
  img[:,959:961]=dark
  if f in (90,500,675):cv.imwrite(str(p/f'preview{s}_{f}.jpg'),img)
  proc.stdin.write(img.tobytes())
 print(s,flush=True)
proc.stdin.close();assert proc.wait()==0

