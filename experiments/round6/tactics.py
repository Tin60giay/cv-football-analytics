from roles import *
sys.path.insert(0,'experiments/bench5')
import metrics
def score(s,method):
    path=bench/f'{s}_tracks.csv' if method=='base' else root/f'{s}_{method}.csv'
    z,d=metrics.positions(s,path)
    a,h=metrics.compare(s+'_'+method,z,d,root)
    a=pd.DataFrame(a)
    a.to_csv(root/f'{s}_{method}_shape.csv',index=False)
    Z=z[z.in_scope]
    e=Z.error.dropna()
    l,r=[v['overlap'] for v in h if v['mode']=='demo']
    row=dict(clip=s,method=method,gt=len(Z),matched=len(e),within2=(e<=2).sum(),recall2=(Z.error<=2).mean(),
             med=e.median(),p90=e.quantile(.9),left=l,right=r,overlap=(l+r)/2,groups=a.center.count(),
             both=a.groupby('frame').center.count().eq(2).sum())
    for k in ['center','width','depth','area','hull_iou']:row[k]=a[k].mean()
    return row
if __name__=='__main__':
    rows=[]
    for s in sys.argv[2:]:
        for method in ['base','consensus']:
            rows.append(score(s,method))
            print(rows[-1],flush=True)
            pd.DataFrame(rows).to_csv(root/f'tactics_{sys.argv[1]}.csv',index=False)
