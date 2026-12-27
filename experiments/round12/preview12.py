from study12 import *
import cv2 as cv,subprocess
sys.path.insert(0,'experiments/tactics4')
from draw import text,bg,mint,fg,muted
colors=[(247,197,64),(70,171,255)]
def video(s,title):
    p=pd.read_csv(out/f'{s}_final.csv')
    r=pd.read_csv(out/f'{s}_actions.csv').iloc[0]
    t=int(r.frame)
    group=p[p.r11_id.isin([r.a,r.b])&p.frame.between(t-18,t+17)]
    for f in range(t-18,t+18):
        im=cv.imread(str(data/s/'img1'/f'{f+1:06}.jpg')) if s in test else prev.old9.archive.image('SNMOT-'+s[1:],f)
        near=group[group.frame.between(f-4,f+4)]
        u=int(np.clip((near.x1+near.x2).mean()/2-190,0,im.shape[1]-380))
        v=int(np.clip((near.y1+near.y2).mean()/2-104,0,im.shape[0]-208))
        canvas=np.full((470,1280,3),bg,np.uint8)
        text(canvas,16,12,f'{title}    /    Khung {f}    /    Đổi ID từ khung {t}',21)
        text(canvas,1020,12,'Tốc độ 0,25×',19,muted)
        for side,col in enumerate(['r11_id','track_id']):
            offset=640*side
            text(canvas,offset+16,48,['Vòng 11','Vòng 12'][side],22,mint if side else fg)
            tile=cv.resize(im[v:v+208,u:u+380],(620,340))
            for j,key in enumerate([r.a,r.b]):
                b=near[(near.frame==f)&(near[col]==key)]
                if b.empty:continue
                a=b.iloc[0]
                x,y,X,Y=np.rint((a[['x1','y1','x2','y2']].values.astype(float)-[u,v,u,v])*[620/380,340/208,620/380,340/208]).astype(int)
                color=colors[j]
                cv.rectangle(tile,(x,y),(X,Y),color,2,cv.LINE_AA)
                x=int(np.clip(x,0,533))
                y=int(np.clip(y-28 if j==0 else Y+4,0,308))
                cv.rectangle(tile,(x,y),(x+83,y+27),bg,-1)
                text(tile,x+4,y+4,f'ID {int(key)}',18,color)
            canvas[80:420,offset+10:offset+630]=tile
        text(canvas,16,434,'Màu biểu thị ID dự đoán. Hai cột dùng cùng hộp phát hiện.',17,muted)
        yield canvas
ff='experiments/soccernet_checkpoint_eval/qa_run/bin/ffmpeg.exe'
cmd=[ff,'-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','1280x470','-r','25','-i','-','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'comparison.mp4')]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
    for s,title in [(test[1],'Watford – Wolves  /  Sửa đúng'),('M170','M170  /  Sửa đúng'),('M139','M139  /  Đổi nhầm')]:
        seq=list(video(s,title))
        cv.imwrite(str(out/f'{s}.jpg'),cv.resize(np.vstack([seq[6],seq[30]]),(960,705)))
        for frame in seq:
            for _ in range(4):proc.stdin.write(frame.tobytes())
assert proc.returncode==0
cap=cv.VideoCapture(str(out/'comparison.mp4'))
assert sum(1 for _ in iter(cap.grab,False))==432
