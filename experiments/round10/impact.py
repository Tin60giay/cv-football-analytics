"""Leave one edge out for diagnostics only. No retuning or changes to output."""
from study10 import *
rows=[]
for s in external:
    p=pd.read_csv(dest/f'{s}_tracks.csv')
    g=old9.get_gt(s)
    n,a,b=matches(p,g)
    ref=score(p.track_id,n+len(g),a,b)
    for r in pd.read_csv(dest/f'{s}_links.csv').itertuples():
        # Split entire downstream path, without re-running assignment.
        ids=p.track_id.copy()
        ids.loc[(ids==ids.at[r.b])&(p.frame>=p.frame.at[r.b])]=r.dst
        test=score(ids,n+len(g),a,b)
        rows.append([s,r.src,r.dst,ref['minority']-test['minority'],ref['idtp']-test['idtp']])
d=pd.DataFrame(rows,columns='clip src dst added_minority added_idtp'.split())
d.to_csv(dest/'impact.csv',index=False)
print(d)
