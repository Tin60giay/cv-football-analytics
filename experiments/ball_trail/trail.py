"""Camera-compensated recent ball trail on cached Boxer + V8 KI. Run from the project root."""
from pathlib import Path
import subprocess,sys,json
import cv2 as cv
import numpy as np
import pandas as pd
sys.path.insert(0,'experiments/tactics4')
from data4 import Source,clips
from draw import text

out=Path('outputs/ball_trail')
out.mkdir(exist_ok=True,parents=True)
ff='experiments/soccernet_checkpoint_eval/qa_run/bin/ffmpeg.exe'
W,H=1280,720
aa=cv.LINE_AA
navy=(32,22,11)
gold=(42,238,255)
cyan=(255,221,32)
pink=(241,118,255)
white=(255,252,237)
muted=(210,191,163)

def paths(xy,gmc,interp,ambiguous,tail=22):
    # Map older centres to the current view before measuring jump distance.
    segments=[]
    for j,pt in enumerate(xy):
        if not np.isfinite(pt).all() or not (0<=pt[0]<1920 and 0<=pt[1]<1080):
            yield []
            segments=[]
            continue
        if segments:
            warp=gmc[j]
            prev=np.array([s[:2] for s in segments])@warp[:,:2].T+warp[:,2]
            if np.linalg.norm(prev[-1]-pt)>105 or ambiguous[j]!=ambiguous[j-1]:
                segments=[]
            else:segments=[(x,y,s[2]) for (x,y),s in zip(prev,segments)]
        segments.append((*pt,int(interp[j])))
        segments=segments[-(5 if ambiguous[j] else tail):]
        yield [[round(float(x)*2/3,1),round(float(y)*2/3,1),k] for x,y,k in segments]

def load(s):
    d=pd.read_csv(f'outputs/possession_v3/{s}.csv')
    g=np.load(f'outputs/ablation7/gmc{s}.npy')
    ki=np.load(f'outputs/round2/{s}.npz')['KI']
    assert np.allclose(ki[:,:2],d[['ball_x','ball_y']],equal_nan=True) and len(d)==750
    return d,list(paths(ki[:,:2],g,ki[:,2],d.multi.to_numpy()))

def marker(im,x,y,c,inter,r=15):
    for col,width in [(navy,5),(c,2)]:
        if inter:
            for k in range(0,360,45):cv.ellipse(im,(x,y),(r,r),0,k,k+25,col,width,aa)
        else:cv.circle(im,(x,y),r,col,width,aa)
    if y>40:
        tri=np.int32([[x-8,y-r-17],[x+8,y-r-17],[x,y-r-7]])
        cv.polylines(im,[tri],True,navy,4,aa)
        cv.fillConvexPoly(im,tri,c,aa)

def paint(im,seq,multi):
    if not seq:return
    pts=np.rint(np.array(seq)[:,:2]).astype(int)
    x,y=map(int,pts[-1])
    l,t=np.maximum(pts.min(0)-18,0)
    r,b=np.minimum(pts.max(0)+19,[W,H])
    tile=im[t:b,l:r]
    if tile.size==0:return
    local=pts-[l,t]
    # Preserve the original pixels of the ball under the ring.
    orig=tile.copy()
    layer=tile.copy()
    for i in range(1,len(seq)):
        a=tuple(local[i-1]);z=tuple(local[i])
        q=1-(len(seq)-i-1)/22
        c=pink if seq[i][2] or seq[i-1][2] else tuple(int(m*(1-q)+n*q) for m,n in zip(cyan,gold))
        if multi:c=(75,152,255)
        if seq[i][2] or seq[i-1][2]:
            n=max(1,int(np.linalg.norm(local[i]-local[i-1])/10))
            for p in np.linspace(a,z,n,endpoint=False):cv.circle(layer,tuple(p.astype(int)),2,c,-1,aa)
        else:
            cv.line(layer,a,z,navy,int(3+4*q),aa)
            cv.line(layer,a,z,c,int(1+4*q),aa)
        if i%4==0:cv.circle(layer,z,3,white,-1,aa)
    cv.addWeighted(layer,.85,tile,.15,0,dst=tile)
    u,v=local[-1]
    tile[max(0,v-10):v+11,max(0,u-10):u+11]=orig[max(0,v-10):v+11,max(0,u-10):u+11]
    marker(im,x,y,pink if seq[-1][2] else ((75,152,255) if multi else gold),seq[-1][2])

def panel(im,x,y,w,h):
    a=im[y:y+h,x:x+w]
    cv.addWeighted(a,.10,np.full_like(a,navy),.90,0,dst=a)

def render(im,s,f,seq,multi):
    if seq:
        x,y,k=seq[-1]
        x,y=int(x),int(y)
        # Put the magnifier on the side opposite the ball.
        left=26 if x>W*.65 else W-250

        a=int(np.clip(x-56,0,W-112));b=int(np.clip(y-32,0,H-64))
        zoom=cv.resize(im[b:b+64,a:a+112],(224,128),interpolation=cv.INTER_CUBIC)
        marker(zoom,(x-a)*2,(y-b)*2,pink if k else (75,152,255) if multi else gold,k,20)
        paint(im,seq,multi)
        panel(im,left-3,530,230,162)
        im[533:661,left:left+224]=zoom
        text(im,left+6,668,'CẬN CẢNH',13,white)
        text(im,left+188,668,'2×',14,cyan)
    c=muted if not seq else pink if seq[-1][2] else (75,152,255) if multi else gold
    status='Mất dấu' if not seq else 'Nhiều ứng viên' if multi else 'Nội suy' if seq[-1][2] else 'Đang bám bóng'
    # Compact broadcast label below the original score area.
    dx=1020 if seq and x<270 and 90<y<225 else 0
    panel(im,25+dx,119,208,60)
    im[119:179,25+dx:29+dx]=c
    text(im,40+dx,128,f'SNMOT  {s}',14,white)
    text(im,160+dx,128,f'{f/25:05.2f} s',14,muted)
    cv.circle(im,(46+dx,162),5,c,-1,aa)
    text(im,60+dx,154,status,16,c)
    return im

def frame(src,s,f):
    a=cv.imdecode(np.frombuffer(src.z.read(src.idx[f'SNMOT-{s}_{f:04d}']),np.uint8),1)
    return cv.resize(a,(W,H),interpolation=cv.INTER_LINEAR)

def encode(name):
    return subprocess.Popen([ff,'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x720','-r','25','-i','-','-an','-c:v','libx264','-threads','4','-crf','19','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(out/name)],stdin=subprocess.PIPE)

if __name__=='__main__':
    src=Source()
    if 'preview' in sys.argv:
        for s,f in [(151,225),(157,431),(163,466),(136,505)]:
            d,a=load(s)
            cv.imwrite(str(out/f'{s}.jpg'),render(frame(src,s,f),s,f,a[f],d.multi.iat[f]))
        sys.exit()
    windows=[(151,142),(157,369),(163,394),(170,205),(136,252),(139,65),(145,340)]
    video=encode('Ball_Trail.mp4')
    demo=encode('Highlights.mp4')
    clean=encode('Source.mp4')
    records=[]
    for s,start in windows:
        d,a=load(s)
        meta=[]
        for f,seq in enumerate(a):
            im=frame(src,s,f)
            clean.stdin.write(im.tobytes())
            meta.append([seq,int(d.multi.iat[f])])
            im=render(im,s,f,seq,d.multi.iat[f])
            video.stdin.write(im.tobytes())
            if start<=f<start+150:demo.stdin.write(im.tobytes())
        records.append(dict(clip=s,start=start,frames=meta))
        print(s,flush=True)
    for p in [video,clean,demo]:
        p.stdin.close()
        assert p.wait()==0
    (out/'tracks.js').write_text('const clips='+json.dumps(records,separators=(',',':'))+';',encoding='utf-8')

