from evaluate import *
sys.path.insert(0,'experiments/tactics4')
from draw import text,fg,bg,mint,muted
import subprocess
ff='experiments/soccernet_checkpoint_eval/qa_run/bin/ffmpeg.exe'
cmd=[ff,'-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','1536x604','-r','25','-i','-','-an','-c:v','libx264','-threads','4','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'comparison.mp4')]
color=[(247,203,61),(75,144,255),(193,184,171)]
red=(72,80,249)
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
    for s in ['SNGS-052','SNGS-051','M170','M116','M067','M103','SNGS-053']:
        while not (out/f'{s}_segments.csv').exists():time.sleep(3)
        new=pd.read_csv(out/f'{s}_segments.csv')
        p=load(s)
        old=variants(p,feature(s,p))['consensus']
        g=gt(s);i,j=matched(g,p)
        flip=int(pd.read_csv(out/('segments_new.csv' if s in fresh else 'segments_old.csv')).set_index('clip').loc[s,'flip'])
        g['color']=(g.team=='right').astype(int)^flip
        keep=g[g.cls==GK]
        if not len(keep):start=0
        else:
            counts=keep.groupby('frame').size().reindex(range(750),fill_value=0)
            start=int(counts.rolling(125).sum().idxmax())-124
        by=[{f:list(a.itertuples()) for f,a in d.groupby('frame')} for d in [old,new,keep]]
        for f in range(start,start+125):
            if s in legacy:pic=archive.image('SNMOT-'+s[1:],f)
            else:pic=cv.imread(f'datasets/bench5/{s}/img1/{f+1:06}.jpg')
            pic=cv.resize(pic,(768,432),interpolation=cv.INTER_AREA)
            im=np.full((604,1536,3),bg,np.uint8)
            for ix in (0,1):
                x=768*ix
                view=im[58:490,x:x+768];view[:]=pic
                text(im,x+16,16,['Vòng 6   /   Vai trò sau phân đội','Vòng 7   /   Thủ môn và đội dự đoán'][ix],21,mint if ix else fg)
                text(im,x+545,19,f'{s}    •    {f/25:05.2f} s',16,muted)
                labels=[]
                for r in by[ix].get(f,[]):
                    X,Y=int(.2*(r.x1+r.x2)),int(.4*r.y2)
                    col=color[int(r.team)] if r.cls!='referee' else red
                    if r.cls==GK:
                        cv.rectangle(view,(int(.4*r.x1)-3,int(.4*r.y1)-4),(int(.4*r.x2)+3,Y+4),col,3)
                        labels.append('AB?'[int(r.team)])
                        cv.putText(view,'GK '+labels[-1],(max(0,min(X-25,700)),max(20,int(r.y1*.4)-9)),0,.6,bg,4,cv.LINE_AA)
                        cv.putText(view,'GK '+labels[-1],(max(0,min(X-25,700)),max(20,int(r.y1*.4)-9)),0,.6,col,2,cv.LINE_AA)
                    else:
                        for c,w in [(bg,4),(col,2)]:cv.ellipse(view,(X,Y),(9,3),0,0,360,c,w,cv.LINE_AA)
                refs=['AB'[r.color] for r in by[2].get(f,[])]
                text(im,x+18,509,'Thủ môn theo nhãn    '+(', '.join(refs) or '–'),17)
                text(im,x+385,509,'Dự đoán    '+(', '.join(labels) or '–'),17)
                text(im,x+18,553,'Đội A',17,color[0]);text(im,x+115,553,'Đội B',17,color[1])
                text(im,x+217,553,'Trọng tài',17,red);text(im,x+366,553,'?   Chưa gán đội',17,muted)
            proc.stdin.write(im)
            if f==start+65:cv.imwrite(str(out/f'{s}.jpg'),im)
        print(s,start)
assert proc.returncode==0
