from evaluate import *
import cv2 as cv
assert digest()==json.loads((dest/'locked.json').read_text())['sha']
timeline=pd.read_csv(dest/'timeline.csv')
assert timeline.groupby(['version','clip']).seconds.sum().round(6).eq(30).all()
a=pd.read_csv(dest/'audit.csv')
a=a[a['mask']==15]
assert len(a)==290
for s in clips:
    d=pd.read_csv(dest/f'{s}.csv')
    assert len(d)==750 and np.array_equal(d.frame,np.arange(750))
    assert d.team.isin([-1,0,1]).all()
    assert (d.t0==(d.team==0).cumsum()).all() and (d.t1==(d.team==1).cumsum()).all()
    assert not (d.multi & (d.team>=0)).any()
    assert not d.loc[d.state.isin(['restart','boundary','multiple']),'holder'].notna().any()
    flags,raw=prepare(s)
    pred=predict(flags,raw,15)
    assert np.array_equal(pred.team,d.team) and np.array_equal(pred.state,d.state)
    q=a[a['clip']==s]
    assert np.array_equal(encode(d)[q.frame],q.pred)
    tracks=people(s)
    for row in d[d.holder.notna()].itertuples():
        assert any(t.track_id==row.holder and t.team==row.team for t in tracks[row.frame])
    print(s,'OK')
if '--video' in sys.argv:
    cap=cv.VideoCapture(str(dest/'Compare_V2_V3.mp4'))
    assert cap.isOpened() and cap.get(cv.CAP_PROP_FPS)==25
    assert sum(1 for _ in iter(cap.grab,False))==5250
    print('Video OK')
