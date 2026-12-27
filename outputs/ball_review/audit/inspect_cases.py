from audit import *
b=pd.read_csv(out/'balls.csv')
def sheet(name,tiles,cols):
    assert len(tiles)%cols==0
    cv2.imwrite(str(out/(name+'.jpg')),np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0,len(tiles),cols)]),[1,95])
def tile(seq,f,x,y,title):
    im=d.image(seq,int(f))
    l,t=int(x)-50,int(y)-42
    img=cv2.copyMakeBorder(im,50,50,50,50,0)[t+50:t+134,l+50:l+150]
    img=cv2.resize(img,(200,168))
    cv2.putText(img,title,(2,15),0,.46,(0,230,255),1,cv2.LINE_AA)
    return img
tiles=[];multi=[];gap=[]
for seq in sorted(clips):
    rows=b[b.seq==seq]
    for row in rows[rows.n==1].sample(6,random_state=56).itertuples():
        tiles.append(tile(seq,row.frame,row.cx,row.cy,seq[-3:]+'/'+str(row.frame)))
    missing=pd.Series(~np.isin(np.arange(750),rows.frame))
    runs=missing.groupby(missing.ne(missing.shift()).cumsum())
    for _,r in runs:
        if r.iloc[0] and len(r)>=5:
            print(seq,r.index.min(),r.index.max())
            f=int(np.mean(r.index))
            img=cv2.resize(d.image(seq,f),(480,270))
            cv2.putText(img,seq[-3:]+'/'+str(f),(4,18),0,.6,(0,230,255),2)
            gap.append(img)
    if len(rows[rows.n>1]):
        print(rows[rows.n>1].groupby('gt_id')[['frame','cx','cy']].agg(['min','max']))
        for f,group in list(rows[rows.n>1].groupby('frame'))[::16]:
            for row in group.itertuples():
                multi.append(tile(seq,row.frame,row.cx,row.cy,'136/'+str(f)+' id'+str(row.gt_id)))
sheet('random',tiles,6)
sheet('multi',multi,4)
if len(gap)%2:gap.append(gap[-1]*0)
sheet('gaps',gap,2)
seq='SNMOT-115'
rows=b[b.seq==seq].reset_index()
step=np.hypot(rows.cx.diff(),rows.cy.diff())
f=int(rows[(step>60)&(step.shift(-1)>60)].frame.iloc[0])
print(rows.iloc[f-1:f+2][['frame','cx','cy']])
sheet('spike',[tile(seq,j,row.cx,row.cy,'115/'+str(j)) for row in [rows.iloc[f-1],rows.iloc[f]] for j in range(f-1,f+2)],3)
for split,sub in b.groupby('split'):
    s=sub[sub.frame%dict(train=5,val=15,test=25)[split]==0]
    print(split,len(s),s.groupby(['seq','frame']).ngroups,'median size',s.w.median(),s.h.median(),'h<12',sum(s.h<12))
print(pd.read_csv(out/'counts.csv').groupby(['game','origin']).size())
