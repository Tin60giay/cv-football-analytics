"""Sanity checks plus an image-based proxy, not ground truth."""
from draw import *

def support(pic,h):
    # Compare projected white markings to bright, low-chroma ridges on the original frame.
    hsv=cv.cvtColor(pic,cv.COLOR_BGR2HSV)
    gray=cv.cvtColor(pic,cv.COLOR_BGR2GRAY)
    ridge=cv.subtract(gray,cv.GaussianBlur(gray,(21,21),5))
    mask=(hsv[:,:,1]<85)&(ridge>14)&(gray>118)
    dist=cv.distanceTransform((~mask).astype('uint8'),cv.DIST_L2,5)
    raster=np.zeros_like(gray)
    for l in lines:
        p=np.int32(project(np.linalg.inv(h),l).clip(-10000,10000))
        cv.polylines(raster,[p],False,1)
    y,x=np.where(raster)
    if len(x)<100:return len(x),np.nan,np.nan
    return len(x),np.mean(dist[y,x]<=5),np.mean(dist[(y+30)%540,(x+30)%960]<=5)

def verify():
    d=pd.read_csv(out/'players.csv')
    a=pd.read_csv(out/'shape.csv')
    assert len(a)==10500 and not a.duplicated(['clip','frame','team']).any()
    assert d.x_m.dropna().between(0,105).all() and d.y_m.dropna().between(0,68).all()
    assert a.width_m.notna().equals(a.n.between(4,10))
    assert a[a.status=='unknown'].n.eq(0).all()
    assert a.width_m.dropna().between(0,68).all() and a.depth_m.dropna().between(0,105).all()
    assert (a.hull_m2.dropna() <= (a.width_m*a.depth_m).dropna()+.15).all()
    source=Source()
    scores=[]
    for s in clips:
        H=np.load(out/f'{s}_H.npy')
        v=a[(a['clip']==s)&(a.team==0)]
        assert np.array_equal(np.isfinite(H).all(axis=(1,2)),v.status.ne('unknown'))
        if '--video' in sys.argv:
            cap=cv.VideoCapture(str(out/f'{s}.mp4'))
            assert cap.isOpened() and cap.get(cv.CAP_PROP_FPS)==25
            assert sum(1 for _ in iter(cap.grab,False))==750
            cap.release()
        for f in range(0,750,12):
            if not np.isfinite(H[f]).all():continue
            scores.append((s,f,*support(source.read(s,f),H[f])))
    b=pd.DataFrame(scores,columns='clip frame pixels support offset'.split())
    b.to_csv(out/'audit.csv',index=False)
    print(b.groupby('clip').median(),b[['support','offset']].median(),len(b))
    print('OK')
if __name__=='__main__':verify()
