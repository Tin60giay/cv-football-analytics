from evaluate import *
sys.path.insert(0,'experiments/bench5')
import metrics
r=[]
for s in ['SNGS-052','SNGS-051','SNGS-032','SNGS-033','SNGS-091']:
    gt,d=metrics.positions(s,out/f'{s}_segments.csv')
    a,h=metrics.compare(s,gt,d,out)
    a=pd.DataFrame(a)
    g=gt[gt.in_scope]
    r.append(dict(clip=s,within2=(g.error<=2).mean(),heat=np.mean([k['overlap'] for k in h if k['mode']=='demo']),
                  hull=a.hull_iou.mean(),width=a.width.mean(),depth=a.depth.mean(),both=a.groupby('frame').center.count().eq(2).sum()))
    print(r[-1])
pd.DataFrame(r).to_csv(out/'tactical.csv',index=False)
