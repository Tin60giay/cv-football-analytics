from metrics import *
a=pd.read_csv(out/'shape.csv')
m=pd.read_csv(out/'heat.csv')
t=pd.read_csv(out/'matches.csv')
p=pd.read_csv(out/'players.csv')
summary=pd.read_csv(out/'summary.csv')
assert not t.duplicated(['clip','frame','track_id']).any()
assert not t.dropna(subset=['iou']).duplicated(['clip','frame','pred_id']).any()
assert not p.duplicated(['clip','frame','track_id']).any()
assert len(t)==29589 and t.x_m.isna().sum()==9
assert t.iou.dropna().min()>=.5 and t.iou.dropna().max()<=1
assert a.hull_iou.dropna().between(0,1.00001).all()
assert np.array_equal(a.center.notna(),a.eligible&a.reported)
assert m.overlap.between(0,1).all() and len(m)==12
assert p.x_m.dropna().between(0,105).all() and p.y_m.dropna().between(0,68).all()
assert len(pd.read_csv(out/'cal_points.csv').image.unique())==100
for s in clips:
    df=t[(t['clip']==s)&t.in_scope]
    for team in (0,1):
        sub=df[df.team==team]
        field=np.load(out/f'{s}_heat.npz')
        A,B=field[f'g{team}'],field[f'p{team}']
        assert np.isclose(A.sum(),1) and np.isclose(B.sum(),1)
        row=m[(m['clip']==s)&(m.team==team)&(m['mode']=='demo')].iloc[0]
        assert row['gt']==len(sub) and np.isclose(1-np.abs(A-B).sum()/2,row.overlap)
    assert df.error.count()==summary[summary['clip']==s].matched.iat[0]
    assert np.allclose(df.error,np.hypot(df.pred_x-df.x_m,df.pred_y-df.y_m),equal_nan=True)
    assert np.isfinite(np.load(out/f'{s}_H.npy')[:,0,0]).sum()==df[df.status!='unknown'].frame.nunique()
    print(s,'frames',df.drop_duplicates('frame').status.value_counts().to_dict())
z=t[t.in_scope]
print('Geometry, full, foot delta on same pairs')
print(z.dropna(subset=['error'])[['geometry_m','error','foot_delta']].quantile([.5,.9]))
print('heat',m.groupby('mode')[['overlap','pearson','jsd']].mean())
print('group count',len(a),a.reported.sum(),a.eligible.sum(),a.center.count())
print('Equal count vs different')
print(a.groupby(a.n_gt==a.n_pred)[['width','depth','center','area','hull_iou']].mean())
print('091 start vs rest')
u=z[z['clip']==clips[2]]
print(u.groupby(u.frame<150).error.quantile([.5,.9]))
print('OK')
