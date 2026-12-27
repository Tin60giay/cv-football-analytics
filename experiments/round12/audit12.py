from study12 import *
sys.path.insert(0,'experiments/round11')
from verify import transitions
import zipfile,zlib

def metrics(split,clips):
    scores=pd.read_csv(out/f'{split}.csv')
    results=[];events=[]
    for s in clips:
        p=pd.read_csv(out/f'{s}_final.csv')
        assert not p.duplicated(['frame','track_id']).any()
        before,x,g,H=inputs(s)
        pd.testing.assert_frame_equal(before,p[before.columns].assign(track_id=p.r11_id),check_dtype=False)
        gt=truth(s)
        _,_,best=prev.matches(p,gt)
        p['gt']=pd.Series(best[0],index=best[1])
        for name,col in [('r11','r11_id'),('multi10','track_id')]:
            z=transitions(gt,p,best,col)
            r=scores[(scores['clip']==s)&(scores.method==name)].iloc[0]
            assert abs(z[-1]-r.idf1)<1e-8
            results.append([s,name,*z])
        act=pd.read_csv(out/f'{s}_actions.csv')
        for r in act.itertuples():
            def vote(key,sign):
                t=p[(p.r11_id==key)&((p.frame-r.frame)*sign).between(4,18)]
                v=t['gt'].value_counts()
                if len(v) and v.iat[0]>=4 and v.iat[0]>=v.sum()*.70:return int(v.index[0])
            a,b,c,d=[vote(k,sg) for sg in (-1,1) for k in (r.a,r.b)]
            status='unclear'
            if None not in (a,b,c,d) and a!=b:
                if (a,b)==(d,c):status='correct'
                elif (a,b)==(c,d):status='false'
            events.append([s,r.frame,r.a,r.b,a,b,c,d,status])
        print(s,results[-2][4],results[-1][4],flush=True)
    df=pd.DataFrame(results,columns='clip method consecutive_switches consecutive_swaps mot_switches mot_idf1'.split())
    df.to_csv(out/f'{split}_switches.csv',index=False)
    print(df.groupby('method').sum(numeric_only=True))
    df=pd.DataFrame(events,columns='clip frame id_a id_b gt_a_before gt_b_before gt_a_after gt_b_after verdict'.split())
    df.to_csv(out/f'{split}_events.csv',index=False)
    print(df.to_string(index=False))

def review():
    z=pd.read_csv(prev.root/'sustained.csv')
    z=z[z['clip'].isin(prev.new)].copy()
    for s,t in z.groupby('clip'):
        q=pd.read_csv(out/f'{s}_final.csv')
        gt=truth(s).set_index(['frame','gt_id'])
        events=pd.read_csv(out/f'{s}_actions.csv')
        props=pd.read_csv(out/f'{s}_proposals.csv')
        for r in t.itertuples():
            u=q[(q.frame.between(r.frame-1,r.frame))&(q.r10_id==r.r10_id)].sort_values('frame')
            assert len(u)==2
            xy=np.c_[(u.x1+u.x2)/2,u.y2]
            z.loc[r.Index,'step_px']=np.linalg.norm(xy[0]-xy[1])
            z.loc[r.Index,'split12']=u.track_id.nunique()>1
            for name,e in [('candidate',props),('action',events)]:
                v=e[(e.a==r.r10_id)|(e.b==r.r10_id)]
                z.loc[r.Index,name+'_within_10']=bool((abs(v.frame-r.frame)<=10).any())
    z.to_csv(out/'review24.csv',index=False)
    print(z[['step_px','split12','candidate_within_10','action_within_10']].describe(include='all'))

def sources():
    with zipfile.ZipFile('colab_upload/V8/soccer_v8.zip') as z:
        train={x.CRC for x in z.infolist() if '/images/train/' in x.filename and x.filename.endswith('.jpg')}
    assert train
    rows=[]
    for s in test:
        files=sorted((data/s/'img1').glob('*.jpg'))
        assert all(t[:-5]!=s[:-5] for t in prev.prev+prev.external)
        rows.append([s,len(files),len(train),sum(zlib.crc32(f.read_bytes()) in train for f in files)])
    pd.DataFrame(rows,columns='clip frames train_crc overlap'.split()).to_csv(out/'sources.csv',index=False)
    print(rows)
if __name__=='__main__':
    if 'test' in sys.argv:
        sources()
        metrics('test',test)
    else:
        review()
        metrics('seen',seen)
