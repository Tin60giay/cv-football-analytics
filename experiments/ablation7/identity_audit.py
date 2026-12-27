"""Diagnostic only. Repeated ID sharing is not an official SoccerNet metric."""
from study import *
import json
from collections import Counter
def mixed(p,g):
    pp=p[p.cls.isin(['player','goalkeeper'])]
    cuts=np.searchsorted(pp.frame.to_numpy(),np.arange(751))
    arr=pp[['track_id',*BOX]].to_numpy(float)
    records=[]
    for f in range(750):
        b,_=g[f];a=arr[cuts[f]:cuts[f+1]]
        if not len(a) or not len(b):continue
        scores=iou(a[:,1:],b[:,5:9])
        r,c=linear_sum_assignment(np.where(scores>=.5,-100-scores,0))
        records.extend((int(a[i,0]),int(b[j,0]),f) for i,j in zip(r,c) if scores[i,j]>=.5)
    byid=defaultdict(Counter)
    for tid,gt,f in records:byid[tid][gt]+=1
    collisions=sum(sum(v>=25 for v in counts.values())>=2 for counts in byid.values())
    minority=sum(sum(cnt.values())-max(cnt.values()) for cnt in byid.values())
    return dict(matched_ids=len(byid),mixed_ids=collisions,matched_boxes=len(records),minority_boxes=minority,minority_rate=minority/len(records))
from collections import defaultdict
if __name__=='__main__':
    chosen=json.loads((root/'selected.json').read_text())['selected']
    rows=[]
    for n in [151,157,163,170,136,139,145]:
        gt=truth(n)
        for tag in ['v7','v8','11m']:
            for name,c in [('basic','A'),('full','F+V+P'),('selected',chosen[tag]['code'])]:
                f=root/str(n)/f'{tag}_{c[0]}.csv.gz'
                while not (root/str(n)/f'{tag}_scores.csv').exists():time.sleep(5)
                p=pd.read_csv(f)
                if '+P' in c:p=p[p.keep]
                rows.append(dict(model=tag,game=9 if n>150 else 8,clip=n,variant=name,code=c,**mixed(p,gt)))
        print(n,flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(root/'identity_audit.csv',index=False)
    a=df.groupby(['game','model','variant'])[['matched_ids','mixed_ids','matched_boxes','minority_boxes']].sum()
    a['minority_rate']=a.minority_boxes/a.matched_boxes
    a.to_csv(root/'identity_summary.csv')
    print(a.to_string())
