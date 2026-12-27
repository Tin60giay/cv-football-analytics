from audit import *
b=pd.read_csv(out/'balls.csv')
rows=[]
for sn,center in [(157,421),(157,671),(157,743),(145,267),(151,477),(170,79)]:
    seq=f'SNMOT-{sn}'
    r=b[b.seq==seq].set_index('frame')
    imgs=[]
    for f in range(center-2,center+3):
        row=r.loc[f]
        img=d.image(seq,f)
        x,y=int(row.cx),int(row.cy)
        cv2.rectangle(img,(int(row.x),int(row.y)),(int(row.x2),int(row.y2)),(0,0,255),1)
        img=cv2.resize(img[y-42:y+42,x-70:x+70],(280,168))
        cv2.putText(img,f'{sn}/{f}',(5,15),0,.48,(0,255,255),1)
        imgs.append(img)
    rows.append(np.hstack(imgs))
cv2.imwrite(str(out/'offset.jpg'),np.vstack(rows),[1,95])
print(np.load(base/'outputs/ablation7/157/0.npz').files[:10])
