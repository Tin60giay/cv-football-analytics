"""Check sampling sensitivity of team density. Neither subset is ground truth."""
from draw import heat, out, np, pd

def main():
    a = pd.read_csv(out/'shape.csv')
    d = pd.read_csv(out/'players.csv').dropna(subset=['x_m','y_m'])
    d = d.merge(a[['clip','frame','team','status','n']],
                on=['clip','frame','team'], validate='many_to_one')
    rows = []
    for (clip,team), group in d[d.n<=10].groupby(['clip','team']):
        maps, counts = [], []
        for status in ['anchor','bridge']:
            sub = group[group.status==status]
            h = heat(sub).astype(float)
            assert h.sum()>0
            maps.append(h/h.sum())
            counts.append(len(sub))
        rows.append((clip,team,*counts,np.minimum(*maps).sum()))
    result = pd.DataFrame(rows,columns=['clip','team','anchor_points','bridge_points','overlap'])
    result.to_csv(out/'stability.csv',index=False)
    print(result, result.overlap.describe())
    audit = pd.read_csv(out/'audit.csv')
    print(audit.support.quantile([.1,.5,.9]), (audit.support<.8).sum())
    print(a.drop_duplicates(['clip','frame']).status.value_counts())

if __name__=='__main__':
    main()
