import sys,hashlib
sys.path.insert(0,'experiments/round6')
from roles import *
from guard import candidates,correct
out=Path('outputs/round9')
data=Path('datasets/round9')
fresh=['v_2QhNRucNC7E_c017','v_dw7LOz17Omg_c053','v_G-vNjfx1GGc_c004']
seen=dev+hold+legacy+['M067','M103','SNGS-053']
def get_gt(s):
    if s not in fresh:return gt(s).query("cls!='referee'").reset_index(drop=True)
    a=pd.read_csv(data/s/'gt/gt.txt',header=None)
    assert a[6].eq(1).all() and a[7].eq(1).all()
    return pd.DataFrame(dict(frame=a[0]-1,gt_id=a[1],x1=a[2],y1=a[3],x2=a[2]+a[4],y2=a[3]+a[5]))
def matches(p,g):
    v=p[p.cls!='referee']
    pairs_all=[];best=[]
    groups=dict(tuple(v.groupby('frame')))
    for f,t in g.groupby('frame'):
        if f not in groups:continue
        q=groups[f]
        a,b=t[box].values[:,None,:],q[box].values[None,:,:]
        area=lambda x:(x[...,2:]-x[...,:2]).prod(-1)
        inter=(np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).clip(0).prod(-1)
        iou=inter/(area(a)+area(b)-inter)
        i,j=np.where(iou>=.5)
        pairs_all.extend(zip(t.gt_id.values[i],q.index.values[j]))
        i,j=linear_sum_assignment(-iou-100*(iou>=.5))
        ok=iou[i,j]>=.5
        best.extend(zip(t.gt_id.values[i[ok]],q.index.values[j[ok]]))
    return len(v),np.array(pairs_all).T,np.array(best).T
def table(a,b):
    x,y=np.unique(a,return_inverse=True)[1],np.unique(b,return_inverse=True)[1]
    m=np.zeros((x.max()+1,y.max()+1),int)
    np.add.at(m,(x,y),1)
    return m
def score(ids,n,allpairs,best):
    values=ids.to_numpy()
    a,b=allpairs
    m=table(a,values[b])
    tp=m[linear_sum_assignment(-m)].sum()
    a,b=best
    z=values[b]
    m=table(a,z)
    changes=pd.Series(z).groupby(a).diff().fillna(0).ne(0).sum()
    return dict(idtp=tp,idf1=2*tp/n,matched=len(b),minority=len(b)-m.max(0).sum(),mixed=((m>0).sum(0)>1).sum(),changes=changes,ids=ids.nunique())
def run(s,modes):
    if s in fresh:
        p=pd.read_csv(out/f'{s}_tracks.csv')
        feat=np.load(out/f'{s}_feature.npy')
        path=out/f'gmc{s}.npy'
    else:
        p=load(s)
        feat=feature(s,p)
        path=old/f'gmc{s[1:]}.npy' if s in legacy else bench/f'gmc{s}.npy'
    c=candidates(p,feat,np.load(path))
    preds={mode:correct(p,c,mode) for mode in modes}
    new=preds[modes[-1]]
    q=p.copy()
    q['before_id']=p.track_id
    q['track_id']=new
    q.to_csv(out/f'{s}_corrected.csv',index=False)
    g=get_gt(s)
    n,allpairs,best=matches(p,g)
    targets=pd.Series(best[0],index=best[1])
    c['cut']=new.values[c.i]!=new.values[c.j]
    c['gt_before']=targets.reindex(c.i).values
    c['gt_after']=targets.reindex(c.j).values
    c.to_csv(out/f'{s}_links.csv',index=False)
    return [dict(clip=s,method=k,gt=len(g),det=n,**score(v,n+len(g),allpairs,best)) for k,v in preds.items()]
def main():
    test='test' in sys.argv
    name='test' if test else 'seen'
    modes=['raw','base','appearance','guard','motion']
    if test:
        lock=json.loads((out/'locked.json').read_text())
        for file,digest in lock['sha'].items():assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest
        assert fresh==lock['test']
        modes=['raw','base',lock['method']]
    results=[]
    for s in fresh if test else seen:
        results.extend(run(s,modes))
        print(s,flush=True)
    a=pd.DataFrame(results)
    a.to_csv(out/f'{name}.csv',index=False)
    b=a.groupby('method').sum(numeric_only=True)
    b['idf1']=2*b.idtp/(b['gt']+b.det)
    b['macro']=a.groupby('method').idf1.mean()
    print(b.round(4).to_string())
if __name__=='__main__':main()
