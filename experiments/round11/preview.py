from study11 import *
import subprocess,cv2 as cv
sys.path.insert(0,'experiments/tactics4')
from draw import text,bg,mint,fg,muted
s=external[0]
p=pd.read_csv(root/f'{s}_final.csv')
_,_,(a,b)=matches(p,truth(s))
p['gt']=pd.Series(a,index=b)
pair=p[p['gt'].isin([3,9])]
pair[['frame','gt','motion_id','r10_id','track_id']].to_csv(root/'pair.csv',index=False)
colors={61:(255,216,83),37:(80,204,255),44:(80,204,255),4:(174,132,255)}
def render(f):
    im=cv.imread(f'datasets/round9/{s}/img1/{f+1:06}.jpg')
    canvas=np.full((450,1280,3),bg,np.uint8)
    text(canvas,20,16,'Tottenham – Arsenal    /    Giao nhau ở khung 344',22)
    text(canvas,1050,17,f'Khung {f:03}    •    0,25×',19,muted)
    x0=int(470+(f-344)*3)
    y0=212
    q=pair[pair.frame==f]
    for side,col in enumerate(['r10_id','track_id']):
        x=side*640
        text(canvas,x+20,55,['Vòng 10','Vòng 11'][side],21,mint if side else fg)
        tile=cv.resize(im[y0:y0+148,x0:x0+310],(620,296),interpolation=cv.INTER_CUBIC)
        for j,gtid in enumerate([3,9]):
            obs=q[q['gt']==gtid]
            color=muted
            label='—'
            if len(obs):
                row=obs.iloc[0]
                key=int(row[col])
                label=f'ID {key}'
                color=colors.get(key,fg)
                u,v,U,V=np.rint((row[['x1','y1','x2','y2']].values.astype(float)-[x0,y0,x0,y0])*2).astype(int)
                cv.rectangle(tile,(u,v),(U,V),color,2,cv.LINE_AA)
                top=v-26 if j==0 else V+2
                top=max(0,min(266,top))
                u=max(0,min(544,u))
                cv.rectangle(tile,(u,top),(u+74,top+24),bg,-1)
                text(tile,u+5,top+3,label,16,color)
            text(canvas,x+20+j*308,398,['Áo đỏ (GT 3)','Áo trắng (GT 9)'][j],18)
            text(canvas,x+178+j*308,398,label,18,color)
        canvas[88:384,x+10:x+630]=tile
    return canvas
ff='experiments/soccernet_checkpoint_eval/qa_run/bin/ffmpeg.exe'
cmd=[ff,'-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','1280x450','-r','25','-i','-','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'comparison.mp4')]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
    for f in range(320,371):
        a=render(f)
        for _ in range(4):proc.stdin.write(a.tobytes())
assert proc.returncode==0
im=np.vstack([render(335),render(360)])
cv.imwrite(str(root/'comparison.jpg'),cv.resize(im,(960,675),interpolation=cv.INTER_AREA))
cap=cv.VideoCapture(str(root/'comparison.mp4'))
assert sum(1 for _ in iter(cap.grab,False))==204

