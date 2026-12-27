import sys,json,hashlib
sys.path.insert(0,'experiments/round10')
from study10 import inputs,seen,prev,external,old9,score,table,matches,Path,correct,candidates,dest as ten
from switches import *
root=Path('outputs/round11')
new=['F_20220220_1_1680_1710','F_20220220_1_1710_1740']
past=seen+prev+external
modes=['loose','medium','strict','cross','repair','cautious','flex','handoff','strong','both','both20']

def read(s):
    if s in past:return inputs(s)
    return pd.read_csv(root/f'{s}_tracks.csv'),np.load(root/f'{s}_feature.npy'),np.repeat(np.eye(2,3)[None],750,axis=0)
def truth(s):
    if s in past:return old9.get_gt(s)
    import polars as pl
    a=pl.read_parquet('datasets/round11/boxes.parquet').filter(pl.col('sequence')==s)
    assert not a['ignore'].any() and a.height==750*23
    return a.select('frame',pl.col('track_id').alias('gt_id'),pl.col('x').alias('x1'),pl.col('y').alias('y1'),(pl.col('x')+pl.col('w')).alias('x2'),(pl.col('y')+pl.col('h')).alias('y2')).to_pandas()
def audit(q,chosen,b):
    gt=pd.Series(b[0],index=b[1])
    def vote(ix):
        v=gt.reindex(ix).value_counts()
        if len(v) and v.iloc[0]>=4 and v.iloc[0]>=.75*v.sum():return int(v.index[0])
    rows=[]
    for r in chosen.itertuples():
        t=q[q.motion_id==r.segment].sort_values('frame')
        a=vote(t[t.frame<r.frame].tail(12).index)
        d=vote(t[t.frame>=r.frame].head(12).index)
        rows.append([r.segment,r.frame,a,d,'unknown' if None in (a,d) else ('same' if a==d else 'different'),q.track_id.at[r.a],q.track_id.at[r.b]])
    return pd.DataFrame(rows,columns='segment frame before after result id_before id_after'.split())
def run(s,methods,save):
    p,x,gmc=read(s)
    nine=correct(p,candidates(p,x,gmc),'motion')
    v10,_=join(nine,edges(p,nine,x,gmc),'global')
    if s in past:assert np.array_equal(v10,pd.read_csv(ten/f'{s}_tracks.csv').track_id)
    ev=peaks(p,nine,x)
    variants={'base':p.track_id,'motion':nine,'r10':v10}
    cuts={}
    for m in methods:
        v,c,l=repair(p,x,gmc,nine,ev,m)
        variants[m]=v
        cuts[m]=c
    q=p.assign(base_id=p.track_id,motion_id=nine,r10_id=v10,track_id=v)
    if save:
        q.to_csv(root/f'{s}_final.csv',index=False)
        ev.to_csv(root/f'{s}_peaks.csv',index=False)
        l.to_csv(root/f'{s}_links.csv',index=False)
    g=truth(s)
    n,a,b=matches(p,g)
    rows=[]
    for m,v in variants.items():
        z=score(v,n+len(g),a,b)
        parts=(table(b[0],v.values[b[1]])>0).sum(1)
        rows.append(dict(clip=s,method=m,labels=len(g),det=n,extra=(parts-1).sum(),cuts=len(cuts.get(m,[])),**z))
    if save:audit(q,c,b).to_csv(root/f'{s}_audit.csv',index=False)
    return rows
def digest():
    return {p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['experiments/round11/switches.py','experiments/round11/study11.py','experiments/round11/prepare11.py','experiments/round10/relink.py','experiments/round9/guard.py','experiments/round9/evaluate9.py']}
def summary(df):
    t=df.groupby('method').sum(numeric_only=True)
    t['idf1']=2*t.idtp/(t.labels+t.det)
    t['macro']=df.groupby('method').idf1.mean()
    print(t[['idf1','macro','minority','extra','changes','cuts']].round(5).to_string())
if __name__=='__main__':
    mode=sys.argv[1]
    clips={'dev':[s for s in past if s not in ['M136','M139','M145']],'seen':past,'test':new}[mode]
    methods=modes
    if mode!='dev':
        lock=json.loads((root/'locked.json').read_text())
        assert lock['files']==digest() and lock['test']==new
        methods=[lock['choice']]
    rows=[]
    for s in clips:
        rows+=run(s,methods,mode!='dev')
        print(s,flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(root/f'{mode}.csv',index=False)
    summary(df)
    if mode=='dev':
        summary(df[df['clip']==external[0]])
        summary(df[df['clip'].isin(['M151','M157','M163','M170'])])
