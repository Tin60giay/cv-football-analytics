from evaluate9 import *
from apply9 import apply
rows=[]
for s in fresh:
    p=pd.read_csv(out/f'{s}_tracks.csv')
    q=pd.read_csv(out/f'{s}_corrected.csv')
    assert apply(p,np.load(out/f'gmc{s}.npy')).track_id.equals(q.track_id)
    g=get_gt(s)
    _,_,(a,b)=matches(p,g)
    p['label']=pd.Series(a,index=b)
    cuts=pd.read_csv(out/f'{s}_links.csv')
    for r in cuts[cuts.cut].itertuples():
        def vote(i,lo,hi):
            v=p[(q.track_id==q.track_id.at[i])&p.frame.between(lo,hi)].label.value_counts()
            if len(v) and v.iloc[0]>=3 and v.iloc[0]>=.8*v.sum():return int(v.index[0])
        x=vote(r.i,r.start-11,r.start)
        y=vote(r.j,r.end,r.end+11)
        result='unknown' if None in (x,y) else ('different' if x!=y else 'same')
        rows.append([s,r.track,r.start,r.end,x,y,result])
d=pd.DataFrame(rows,columns='clip id start end left_gt right_gt result'.split())
d.to_csv(out/'windows.csv',index=False)
print(pd.crosstab(d['clip'],d.result,margins=True))
