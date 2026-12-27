from study10 import *
import cv2 as cv,zipfile,zlib
def verify(s):
    p,_,_=inputs(s)
    q=pd.read_csv(dest/f'{s}_tracks.csv')
    pd.testing.assert_frame_equal(q[p.columns].assign(track_id=q.base_id),p,check_dtype=False)
    assert q.groupby('motion_id').track_id.nunique().max()==1
    assert not q.duplicated(['track_id','frame']).any()
    e=pd.read_csv(dest/f'{s}_links.csv')
    assert q.motion_id.nunique()-q.track_id.nunique()==len(e)
    g=old9.get_gt(s)
    _,_,(a,b)=matches(p,g)
    q['truth']=pd.Series(a,index=b)
    groups=dict(tuple(q.groupby('motion_id')))
    def vote(t):
        v=t.truth.value_counts()
        if len(v) and v.iloc[0]>=3 and v.iloc[0]>=v.sum()*.8:return int(v.index[0])
    rows=[]
    for r in e.itertuples():
        l=groups[r.src].sort_values('frame')
        h=groups[r.dst].sort_values('frame')
        assert l.frame.max()<h.frame.min() and l.track_id.iloc[0]==h.track_id.iloc[0]
        x=vote(l.tail(20))
        y=vote(h.head(20))
        kind='unknown' if None in (x,y) else ('same' if x==y else 'different')
        rows.append([s,r.src,r.dst,l.track_id.iloc[0],l.frame.max(),h.frame.min(),x,y,kind,r.parent])
    return rows

def panel(s,r):
    q=pd.read_csv(dest/f'{s}_tracks.csv')
    tiles=[]
    for k,t,gid in [(r.src,r.start,r.left_gt),(r.dst,r.end,r.right_gt)]:
        b=q[(q.motion_id==k)&(q.frame==t)].iloc[0]
        im=cv.imread(str(data/s/'img1'/f'{t+1:06}.jpg'))
        cv.rectangle(im,(round(b.x1),round(b.y1)),(round(b.x2),round(b.y2)),(0,240,255),2)
        x=int(np.clip((b.x1+b.x2)/2-220,0,im.shape[1]-440))
        y=int(np.clip((b.y1+b.y2)/2-101,0,im.shape[0]-202))
        tile=np.full((264,440,3),(39,28,18),np.uint8)
        tile[62:]=im[y:y+202,x:x+440]
        cv.putText(tile,f'{s[-4:]}    f{t}    GT vote {int(gid)}',(12,23),0,.55,(235,235,235),1,cv.LINE_AA)
        cv.putText(tile,f'R9 #{k}    R10 #{r.new_id}',(12,50),0,.65,(90,225,255) if r.result=='same' else (90,95,255),2,cv.LINE_AA)
        tiles.append(tile)
    return np.hstack(tiles)

def overlap():
    with zipfile.ZipFile('colab_upload/V8/soccer_v8.zip') as z:
        train={x.CRC for x in z.infolist() if '/images/train/' in x.filename and x.filename.endswith('.jpg')}
    assert train
    rows=[];images=[]
    for s in external:
        assert s in (data/'val.txt').read_text().split() and s in (data/'football.txt').read_text().split()
        assert all(k[:-5]!=s[:-5] for k in prev+(data/'train.txt').read_text().split())
        files=sorted((data/s/'img1').glob('*.jpg'))
        crc=sum(zlib.crc32(f.read_bytes()) in train for f in files)
        rows.append([s,len(files),len(train),crc])
        images.append(cv.resize(cv.imread(str(files[len(files)//2])),(640,360)))
    cv.imwrite(str(dest/'sources.jpg'),np.vstack(images))
    print(rows)
    pd.DataFrame(rows,columns=['clip','frames','train_crc','overlap']).to_csv(dest/'overlap.csv',index=False)
if __name__=='__main__':
    if 'overlap' in sys.argv:overlap()
    else:
        rows=[]
        for s in seen+prev+external:rows.extend(verify(s))
        df=pd.DataFrame(rows,columns='clip src dst new_id start end left_gt right_gt result parent'.split())
        df.to_csv(dest/'audit.csv',index=False)
        print(pd.crosstab(df['clip'].isin(external),df.result))
        tiles=[]
        for s in external:
            t=df[df['clip']==s]
            for typ in ['same','different']:
                a=t[t.result==typ].sort_values('start')
                if not a.empty:tiles.append(panel(s,a.iloc[0]))
        if tiles:cv.imwrite(str(dest/'examples.jpg'),np.vstack(tiles))
