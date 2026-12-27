from evaluate import *
for s in ['SNGS-051','M170','M116','M145']:
    p=load(s);g=gt(s);i,j=matched(g,p)
    p['hit']=False;p.loc[j,'hit']=g.loc[i,'cls'].eq(GK).values
    p['side']='';p.loc[j,'side']=g.loc[i,'team'].values
    p['original']=p.cls.eq(GK)
    a=pd.read_csv(out/f'{s}_selected.csv')
    p['selected']=a.cls.eq(GK)
    t=pd.read_csv(out/f'{s}_tracks.csv').set_index('id')
    t=t.join(p.groupby('track_id')[['hit','selected']].sum())
    print(s)
    print(t[(t.hit>0)|(t.votes>15)|(t.selected>5)].round(2).to_string())
    print(pd.crosstab(p[p.hit].side,a[p.hit].team))
    p['x'],p['y']=project(s,p).T
    print(p[p.hit].groupby('side').agg({'x':['min','median','max'],'y':'median'}))
    print(p[a.cls=='player'].groupby(a.team).x.mean())
