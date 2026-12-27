from refine import *
sys.path.insert(0,'experiments/bench5')
from truth import truth,pd
from scipy.optimize import linear_sum_assignment

def measure(s,target):
    g=truth(s)
    g=g[g.x_m.between(0,105)&g.y_m.between(0,68)].copy()
    p=pd.read_csv(src/f'{s}_tracks.csv')
    groups=dict(tuple(p[p.cls=='player'].groupby('frame')))
    cols=['x1','y1','x2','y2']
    cameras=[np.load(d/f'{s}_H.npy') for d in (src,target)]
    errors=np.full((len(g),2),np.nan)
    g.reset_index(drop=True,inplace=True)
    for f,t in g.groupby('frame'):
        if f not in groups or not np.isfinite(cameras[0][f]).all():continue
        a=t[cols].values[:,None,:]
        b=groups[f][cols].values[None,:,:]
        area=lambda z:(z[...,2:]-z[...,:2]).prod(-1)
        inter=(np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).clip(0).prod(-1)
        iou=inter/(area(a)+area(b)-inter)
        i,j=linear_sum_assignment(-iou-100*(iou>=.5))
        ok=iou[i,j]>=.5
        i,j=i[ok],j[ok]
        if not len(i):continue
        box=b[0,j]
        uv=np.c_[(box[:,0]+box[:,2])/4,box[:,3]/2]
        for k,H in enumerate(cameras):
            xy=project(H[f],uv)
            good=((xy>=0)&(xy<=[105,68])).all(1)&(uv[:,1]<538)
            errors[t.index[i[good]],k]=np.linalg.norm(xy[good]-t[['x_m','y_m']].values[i[good]],axis=1)
    g[['base','refined']]=errors
    g['clip']=s
    return g

if __name__=='__main__':
    target=dest/'lines' if '--lines' in sys.argv else dest
    g=pd.concat([measure('SNGS-'+s,target) for s in ['091','033','052','032','051','053']],ignore_index=True)
    g.to_csv(target/'errors.csv.gz',index=False)
    rows=[]
    for name,t in [*g.groupby('clip'),('first150',g[(g['clip']=='SNGS-091')&(g.frame<150)]),('bench5',g[g['clip'].isin(['SNGS-091','SNGS-033','SNGS-052'])]),('all',g)]:
        common=t.dropna(subset=['base','refined'])
        for k in ['base','refined']:
            e=t[k]
            rows.append([name,k,len(t),e.count(),e.median(),e.quantile(.9),(e<=2).sum(),(e<=2).mean(),len(common),common[k].median(),common[k].mean()])
    a=pd.DataFrame(rows,columns='clip method gt valid median p90 hits recall2 common paired_med paired_mean'.split())
    a.to_csv(target/'scores.csv',index=False)
    print(a.round(4).to_string(index=False))

