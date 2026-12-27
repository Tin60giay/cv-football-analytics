from geometry import *
import pandas as pd

def analyse(s):
    H,log,good = calibrate(s)
    d = pd.read_csv(out.parent/f'ablation7/chosen_tracks/SNMOT-{s}_v8.csv.gz')
    assert set(d.config)=={'C+V'}
    d = d[d.cls.isin(['player','goalkeeper'])].copy().reset_index(drop=True)
    d['u'] = (d.x1+d.x2)/4
    d['v'] = d.y2/2
    d['x_m'] = d['y_m'] = np.nan
    d.loc[d.cls!='player','team'] = -1
    stats = []
    for f in range(750):
        status = 'anchor' if f in good else 'bridge' if np.isfinite(H[f]).all() else 'unknown'
        sub = d[(d.frame==f)&(d.v<538)]
        if status!='unknown' and len(sub):
            xy = project(H[f],sub[['u','v']].values)
            ok = ((xy>=0)&(xy<=[105,68])).all(axis=1)
            d.loc[sub.index[ok],['x_m','y_m']] = xy[ok]
        for team in [0,1]:
            pts = d.loc[sub.index]
            pts = pts[pts.team==team][['x_m','y_m']].dropna().values
            metrics = [np.nan]*5
            if 4<=len(pts)<=10:
                depth,width = np.ptp(pts,axis=0)
                area = cv.contourArea(cv.convexHull(pts.astype('f')))
                metrics = [*pts.mean(axis=0),width,depth,area]
            stats.append([s,f,status,team,len(pts),*metrics])
    d.insert(0,'clip',s)
    return d,stats,log

if __name__=='__main__':
    players,stats,log = [],[],[]
    for s in clips:
        d,r,l = analyse(s)
        players.append(d)
        stats.extend(r)
        log.extend(l)
    pd.concat(players).to_csv(out/'players.csv',index=False,float_format='%.4f')
    a = pd.DataFrame(stats,columns='clip frame status team n cx_m cy_m width_m depth_m hull_m2'.split())
    a.to_csv(out/'shape.csv',index=False,float_format='%.3f')
    b = pd.DataFrame(log,columns='clip frame detected direct augmented inliers fit_px'.split())
    b.to_csv(out/'anchors.csv',index=False)
    summary = []
    for s in clips:
        v = a[a['clip']==s]
        k = b[b['clip']==s]
        both = v.groupby('frame').width_m.count().eq(2).sum()
        summary.append([s,k.direct.sum(),k.augmented.sum(),(v.status=='anchor').sum()//2,
                        (v.status!='unknown').sum()//2,both,k.fit_px.median()])
    t = pd.DataFrame(summary,columns='clip direct augmented kept available both median_fit_px'.split())
    t.to_csv(out/'summary.csv',index=False)
    print(t)


