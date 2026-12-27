from roles import *
sys.path.insert(0,'experiments/tactics4')
from draw import cv,text,bg,fg,mint,muted,pitch
import subprocess
number=sys.argv[1] if len(sys.argv)>1 else '052'
s='SNGS-'+number
groups=[]
for p in [load(s),pd.read_csv(root/f'{s}_consensus.csv')]:
    groups.append({f:list(q.itertuples()) for f,q in p.groupby('frame')})
ff='experiments/soccernet_checkpoint_eval/qa_run/bin/ffmpeg.exe'
cmd=[ff,'-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','1536x582','-r','25','-i','-','-an','-c:v','libx264','-threads','4','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'roles052.mp4')]
colors={'player':mint,'referee':(90,84,255),'goalkeeper':(255,193,64)}
cmd[-1]=str(root/f'roles{number}.mp4')
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
    for f in range(750):
        path=Path('datasets/bench5')/s/'img1'/f'{f+1:06}.jpg'
        pic=cv.resize(cv.imread(str(path),cv.IMREAD_REDUCED_COLOR_2),(768,432))
        im=np.full((582,1536,3),bg,np.uint8)
        for i,g in enumerate(groups):
            x=i*768
            text(im,x+18,18,['Vòng 5    /    Vai trò gốc','Vòng 6    /    Màu áo và bỏ phiếu theo track'][i],21,fg if not i else mint)
            text(im,x+600,22,f'{number}    •    {f/25:.2f} s',16,muted)
            v=im[58:490,x:x+768]
            v[:]=pic
            for r in g.get(f,[]):
                pt=int((r.x1+r.x2)*.2),int(r.y2*.4)
                for c,w in [(bg,5),(colors[r.cls],3)]:cv.ellipse(v,pt,(10,4),0,0,360,c,w,cv.LINE_AA)
            for j,(k,c) in enumerate(colors.items()):
                n=sum(r.cls==k for r in g.get(f,[]))
                text(im,x+20+225*j,506,['Cầu thủ','Trọng tài','Thủ môn'][j]+f'   {n}',19,c)
            text(im,x+20,547,'Số lượng theo dự đoán trong ảnh. Màu vòng thể hiện vai trò.',15,muted)
        proc.stdin.write(im)
        if f==320:cv.imwrite(str(root/f'roles{number}.jpg'),im)
assert proc.returncode==0
im=np.full((625,1140,3),bg,np.uint8)
text(im,26,19,s+'     /     Mật độ cầu thủ theo nhãn đội GSR',24,mint)
for x,name in zip([28,402,775],['Tham chiếu GSR','Vòng 5','Vòng 6']):
    text(im,x,69,name,18)
for team in [0,1]:
    a,b=[np.load(root/f'{s}_{m}_heat.npz') for m in ['base','consensus']]
    fields=[a[f'g{team}'],a[f'p{team}'],b[f'p{team}']]
    peak=max(h.max() for h in fields)
    for j,(x,h) in enumerate(zip([28,402,775],fields)):
        y=109+team*256
        pal=np.array([(48,50,20),(139,190,16),(133,232,255)])
        mat=np.stack([np.interp(np.sqrt(h/peak),[0,.6,1],c) for c in pal.T],axis=2).astype('uint8')
        pitch(mat,3)
        im[y:y+205,x:x+316]=mat
        text(im,x,y+218,('Left','Right')[team] if not j else f'Chồng lấp   {100*np.minimum(fields[0],h).sum():.2f}%',17,mint if j==2 else fg)
cv.imwrite(str(root/f'heat{number}.png'),im)
