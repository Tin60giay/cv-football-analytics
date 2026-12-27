from study11 import *
from apply11 import apply
def transitions(g,p,best,col):
    # Same annotated identity assigned a different prediction on the next frame.
    a,b=best
    m=pd.DataFrame(dict(f=p.frame.values[b],person=a,tid=p[col].values[b]))
    assert not m.duplicated(['f','person']).any() and not m.duplicated(['f','tid']).any()
    z=m.sort_values(['person','f']).groupby('person')
    switches=((z.f.diff()==1)&(z.tid.diff()!=0)).sum()
    y=m.sort_values(['tid','f']).groupby('tid')
    swaps=((y.f.diff()==1)&(y.person.diff()!=0)).sum()
    # MOT-style identity switches under the accumulated matching protocol.
    import motmetrics as mm
    v=p[p.cls!='referee']
    groups=dict(tuple(v.groupby('frame')))
    acc=mm.MOTAccumulator(auto_id=True)
    def boxes(t):
        ar=t[['x1','y1','x2','y2']].values.astype(float)
        ar[:,2:]-=ar[:,:2]
        return ar
    for f,t in g.groupby('frame'):
        r=groups.get(f,v.iloc[:0])
        mat=mm.distances.iou_matrix(boxes(t),boxes(r),max_iou=.5)
        acc.update(t.gt_id.values,r[col].values,mat)
    d=mm.metrics.create().compute(acc,metrics=['num_switches','idf1']).iloc[0]
    return int(switches),int(swaps),int(d.num_switches),d.idf1
def main(clips,split):
    rows=[]
    report=pd.read_csv(root/f'{split}.csv')
    for s in clips:
        p,x,gmc=read(s)
        q=pd.read_csv(root/f'{s}_final.csv')
        assert not q.duplicated(['frame','track_id']).any()
        pd.testing.assert_frame_equal(q[p.columns].assign(track_id=q.base_id),p,check_dtype=False)
        if s in [external[0],*new]:
            v,_,_=apply(p,x,gmc)
            assert v.track_id.equals(q.track_id)
        g=truth(s)
        _,_,best=matches(q,g)
        for k,col in [('r10','r10_id'),('both','track_id')]:
            row=transitions(g,q,best,col)
            score=report[(report['clip']==s)&(report.method==k)].iloc[0]
            assert abs(row[-1]-score.idf1)<1e-8,(s,row,score)
            rows.append([s,k,*row])
        print(s,rows[-2][2:5],rows[-1][2:5],flush=True)
    df=pd.DataFrame(rows,columns='clip method consecutive_switches consecutive_swaps mot_switches mot_idf1'.split())
    df.to_csv(root/f'{split}_switches.csv',index=False)
    print(df.groupby('method').sum(numeric_only=True))
if __name__=='__main__':
    main(new,'test') if 'test' in sys.argv else main(past,'seen')
