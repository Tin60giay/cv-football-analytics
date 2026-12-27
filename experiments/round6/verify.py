from roles import *
import hashlib,cv2
assert hashlib.sha256(Path('experiments/round6/roles.py').read_bytes()).hexdigest().upper() in (root/'locked.txt').read_text()
result=[]
for f in ['dev','legacy','hold','old_models','detection']:
    a=pd.read_csv(root/f'{f}.csv')
    if f=='detection':
        assert len(a)==80
        a=a[~a['clip'].str.startswith('SNGS')]
        assert a.groupby('method').n.sum().eq(372).all()
    assert not a.duplicated(['clip','method']).any()
    for m,d in a.groupby('method'):
        z=d.sum(numeric_only=True)
        row=dict(split=f,method=m,clips=len(d),PtoR=z.PtoR,RtoP=z.RtoP)
        for k in 'PRG':
            assert (d[k+'tp']<=d[[k+'gt',k+'det']].min(axis=1)).all()
            row[k+'f1']=2*z[k+'tp']/max(1,z[k+'gt']+z[k+'det'])
        result.append(row)
r=pd.DataFrame(result)
r.to_csv(root/'summary.csv',index=False)
print(r[r.method.isin(['base','consensus','v7','11m','v8','sparse'])].round(4).to_string(index=False))
for s in dev+legacy+hold+['RF']:
    a=load(s)
    b=pd.read_csv(root/f'{s}_consensus.csv')
    assert np.allclose(a[['frame','track_id',*box]],b[['frame','track_id',*box]])
    print(s,'role changes',(a.cls!=b.cls).sum())
    if s in legacy:
        assert np.array_equal(a.cls,b.cls) and np.allclose(a.team,b.team,equal_nan=True)
for n in ['051','052']:
    cap=cv2.VideoCapture(str(root/f'roles{n}.mp4'))
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS)==25
    assert sum(1 for _ in iter(cap.grab,False))==750
    cap.release()
a=pd.concat([pd.read_csv(root/f'tactics_{k}.csv') for k in ['dev',*hold[:2]]])
assert len(a)==10 and a.overlap.between(0,1).all()
for v in a.itertuples():
    assert np.isclose(v.recall2,v.within2/v.gt)
    if v.method=='base' and v.clip in dev:
        prev=pd.read_csv(bench/'summary.csv').set_index('clip').loc[v.clip]
        assert np.isclose(prev.recall2,v.recall2) and np.isclose(prev.width,v.width)
a.to_csv(root/'tactics.csv',index=False)
print(a[['clip','method','recall2','overlap','both','hull_iou']].round(4).to_string(index=False))
print('OK')
