from estimate import *
import zipfile,cv2 as cv,subprocess,functools
from PIL import Image,ImageDraw,ImageFont
root=out.parents[1];ff=str(root/'experiments/soccernet_checkpoint_eval/qa_run/bin/ffmpeg.exe')
z=zipfile.ZipFile(root/'colab_upload/V8/soccer_v8.zip')
idx={Path(x).stem:x for x in z.namelist() if x.endswith('.jpg') and '/train/' not in x}
cv.setNumThreads(1)
colors=[(245,191,40),(76,142,255),(196,193,187)]
white=(252,251,248);gray=(187,169,150);dark=(32,22,15);green=(108,247,166)
@functools.lru_cache(None)
def font(sz,bold):return ImageFont.truetype('C:/Windows/Fonts/arial'+('bd' if bold else '')+'.ttf',sz)
@functools.lru_cache(4096)
def label(s,c,sz,bold):
 im=Image.new('RGB',(int(font(sz,bold).getlength(s))+4,sz+12),dark)
 ImageDraw.Draw(im).text((1,2),s,font=font(sz,bold),fill=c,anchor='lt')
 return np.array(im)
def txt(x,y,s,c=white,sz=20,bold=True,right=False):
 v=label(s,c,sz,bold);h,w=v.shape[:2];x-=w if right else 0
 img[y:y+h,x:x+w]=v
def timecode(f):return f'{f//25:02d}.{f%25*4:02d}'
labels={'lost':'Mất dấu bóng','duel':'Tranh chấp','free':'Chưa rõ người giữ','fast':'Bóng đi nhanh','brief':'Chạm bóng ngắn','pass':'Chuyền cùng đội','carry':'Giữ quyền kiểm soát'}
order=[151,157,163,170,136,139,145]
for s in order:
 people=tracks(s);d=pd.read_csv(out/f'{s}.csv')
 dest=out/f'VAR_{s}.mp4'
 p=subprocess.Popen([ff,'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x840','-r','25','-i','-','-an','-c:v','libx264','-threads','4','-crf','18','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)
 img=np.empty((840,1280,3),np.uint8);scale=2/3
 for r in d.itertuples():
    f=r.frame
    src=cv.imdecode(np.frombuffer(z.read(idx[f'SNMOT-{s}_{f:04d}']),np.uint8),1)
    cv.resize(src,(1280,720),dst=img[:720]);img[720:]=dark
    holder=None
    for a in people.get(f,[]):
        if a.cls not in ('player','goalkeeper'):continue
        x,y=int((a.x1+a.x2)/3),int(a.y2*scale);col=colors[a.team]
        if a.track_id==r.holder:
            holder=a;continue
        for c,w in [(dark,4),(col,2)]:cv.ellipse(img[:720],(x,y),(13,4),0,0,360,c,w,cv.LINE_AA)
    assert (holder is None)==pd.isna(r.holder)
    if holder:
        a=holder;x,y=int((a.x1+a.x2)/3),int(a.y2*scale);top=max(37,int(a.y1*scale)-6)
        for c,w in [(dark,8),(green,4)]:cv.ellipse(img[:720],(x,y),(20,7),0,0,360,c,w,cv.LINE_AA)
        tri=np.int32([[x-9,top-11],[x+9,top-11],[x,top]])
        cv.fillConvexPoly(img,tri,green,cv.LINE_AA);cv.polylines(img,[tri],True,dark,1,cv.LINE_AA)
        tx=max(1,min(x-28,1222));cv.rectangle(img,(tx,top-35),(tx+56,top-12),dark,-1)
        cv.putText(img,'#'+str(int(r.holder)),(tx+5,top-17),0,.52,green,1,cv.LINE_AA)
    if np.isfinite(r.ball_x):
        pt=(int(r.ball_x*scale),int(r.ball_y*scale))
        for c,w in [(dark,4),((255,140,235) if r.interpolated else white,2)]:cv.circle(img[:720],pt,11,c,w,cv.LINE_AA)
    cv.rectangle(img,(0,720),(int((f+1)*1280/750),722),green,-1)
    txt(22,739,f'SNMOT   /   {s}',gray,16);txt(22,766,timecode(f)+' s',white,25);txt(22,803,f'Khung {f:03d}  /  750',gray,15,False)
    total=r.t0+r.t1
    txt(246,739,'KIỂM SOÁT BÓNG   /   LŨY KẾ',gray,15)
    pct=int(round(r.a_pct*10)) if total else 0
    txt(246,766,'Đội A    '+(f'{pct/10:.1f}%' if total else '—'),colors[0],23)
    txt(856,766,(f'{(1000-pct)/10:.1f}%' if total else '—')+'    Đội B',colors[1],23,True,True)
    img[802:812,246:856]=gray
    if total:
        split=246+round(610*r.t0/total);img[802:812,246:split]=colors[0];img[802:812,split:856]=colors[1]
    txt(907,739,'HIỆN TẠI',gray,15)
    name=['Đội A','Đội B','Chưa rõ đội'][r.team]
    msg=(name+'   •   #'+str(int(r.holder))) if holder else labels[r.state]+('  /  '+name if r.team>=0 else '')
    txt(907,764,msg,green if holder else white,21)
    txt(907,801,f'Đã gán đội  {total/25:.1f}s   /   Chưa rõ  {(f+1-total)/25:.1f}s',gray,16,False)
    p.stdin.write(img.tobytes())
 p.stdin.close();assert p.wait()==0;print(s,flush=True)
(out/'playlist.txt').write_text(''.join("file 'VAR_%d.mp4'\n"%s for s in order))
subprocess.run([ff,'-v','error','-y','-f','concat','-safe','0','-i',str(out/'playlist.txt'),'-c','copy','-movflags','+faststart',str(out/'Ball_Possession_VAR.mp4')],check=True)
