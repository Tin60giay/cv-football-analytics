from evaluate9 import *
import cv2 as cv

def panel(s):
    t=pd.read_csv(out/f'{s}_links.csv')
    p=pd.read_csv(out/f'{s}_corrected.csv')
    a=t[t.cut].dropna(subset=['gt_before','gt_after'])
    a=a[a.gt_before!=a.gt_after]
    if a.empty:return
    row=a.sort_values('jump').iloc[-1]
    tiles=[]
    for i,gtid in [(row.i,row.gt_before),(row.j,row.gt_after)]:
        b=p.loc[int(i)]
        im=cv.imread(str(data/s/'img1'/f'{b.frame+1:06}.jpg'))
        cv.rectangle(im,(round(b.x1),round(b.y1)),(round(b.x2),round(b.y2)),(0,255,255),3)
        x=int(np.clip((b.x1+b.x2)/2-240,0,im.shape[1]-480))
        y=int(np.clip((b.y1+b.y2)/2-126,0,im.shape[0]-252))
        tile=np.zeros((305,480,3),np.uint8)
        tile[53:]=im[y:y+252,x:x+480]
        cv.putText(tile,f'{s}    f{b.frame}    GT {int(gtid)}',(10,21),0,.55,(255,255,255),1,cv.LINE_AA)
        cv.putText(tile,f'C+V  #{b.before_id}      Round 9  #{b.track_id}',(10,45),0,.62,(90,220,255),2,cv.LINE_AA)
        tiles.append(tile)
    return np.hstack(tiles)
rows=[a for s in fresh if (a:=panel(s)) is not None]
if rows:cv.imwrite(str(out/'examples.jpg'),np.vstack(rows))
