from evaluate import *
from segments import segment
assert digest()==json.loads((out/'locked.json').read_text())['sha256']
assert hashlib.sha256(Path('experiments/round7/segments.py').read_bytes()).hexdigest()==(out/'segments.sha256').read_text().strip().lower()
data=[]
for split in ['old','fresh']:
    name='segments_new' if split=='fresh' else 'segments_old'
    a=pd.read_csv(out/f'{split}.csv')
    b=pd.read_csv(out/f'{name}.csv')
    for _,v in b.iterrows():
        s=v['clip']
        raw=load(s)
        pred=pd.read_csv(out/f'{s}_segments.csv')
        assert np.allclose(raw[['frame','track_id',*box]],pred[['frame','track_id',*box]])
        assert not pred.duplicated(['frame','track_id']).any()
        assert pred.loc[pred.cls.eq(GK),'team'].isin([0,1]).all()
        assert 0<=v.combined<=v.Gtp<=min(v.Ggt,v.Gdet)
        assert np.isclose(v.Gf1,2*v.Gtp/(v.Ggt+v.Gdet))
    assert len(b)==(13 if split=='old' else 3)
    data.append(pd.concat([a,b],ignore_index=True).assign(split=split))
d=pd.concat(data)
rows=[]
for name,df in [('old',data[0]),('seven',d[d['clip'].isin(legacy)]),('fresh',data[1]),('all',d)]:
    for m,q in df.groupby('method'):
        v=q.sum(numeric_only=True)
        row=dict(split=name,method=m,gt=v.Ggt,pred=v.Gdet,tp=v.Gtp,precision=v.Gtp/v.Gdet,
              recall=v.Gtp/v.Ggt,f1=2*v.Gtp/(v.Ggt+v.Gdet),correct=v.combined,
              team_on_matched=v.combined/v.Gtp,joint_recall=v.combined/v.Ggt,
              PtoR=v.PtoR,RtoP=v.RtoP,player_f1=2*v.Ptp/(v.Pgt+v.Pdet),ref_f1=2*v.Rtp/(v.Rgt+v.Rdet))
        rows.append(row)
r=pd.DataFrame(rows)
r.to_csv(out/'summary.csv',index=False)
print(r[r.method.isin(['v5','v6','local','segments'])].round(4).to_string(index=False))
print(data[1][data[1].method.isin(['v6','local','segments'])][['clip','method','Ggt','Gdet','Gtp','Gf1','combined']].round(4))
print('Verified')
