import sys,json,hashlib
sys.path.insert(0,'experiments/round9')
import evaluate9 as old9
from evaluate9 import out,data,seen,load,feature,bench,legacy,old,candidates,correct,matches,score,table,Path
from relink import *
dest=Path('outputs/round10')
external=['v_ITo3sCnpw_k_c011','v_i2_L4qquVg0_c009']
prev=list(old9.fresh)
old9.fresh=prev+external
variants=['return','strict','safe','normal','wide','global']
def inputs(s):
    if s in old9.fresh:
        return pd.read_csv(out/f'{s}_tracks.csv'),np.load(out/f'{s}_feature.npy'),np.load(out/f'gmc{s}.npy')
    p=load(s)
    path=old/f'gmc{s[1:]}.npy' if s in legacy else bench/f'gmc{s}.npy'
    return p,feature(s,p),np.load(path)
def run(s,methods,chosen=None):
    p,x,gmc=inputs(s)
    nine=correct(p,candidates(p,x,gmc),'motion')
    if s not in external:assert np.array_equal(nine,pd.read_csv(out/f'{s}_corrected.csv').track_id)
    e=edges(p,nine,x,gmc)
    pred={'base':p.track_id,'motion':nine}
    for m in methods:
        pred[m],links=join(nine,e,m)
        assert not p.assign(track_id=pred[m]).duplicated(['frame','track_id']).any()
        if chosen==m:
            q=p.assign(base_id=p.track_id,motion_id=nine,track_id=pred[m])
            q.to_csv(dest/f'{s}_tracks.csv',index=False)
            links.to_csv(dest/f'{s}_links.csv',index=False)
    g=old9.get_gt(s)
    n,a,b=matches(p,g)
    rows=[]
    for k,v in pred.items():
        z=score(v,len(g)+n,a,b)
        counts=table(b[0],v.values[b[1]])
        parts=(counts>0).sum(1)
        rows.append(dict(clip=s,method=k,labels=len(g),det=n,people=len(parts),multi=(parts>1).sum(),extra=(parts-1).sum(),stable_extra=np.maximum(0,(counts>=5).sum(1)-1).sum(),**z))
    return rows
def summarize(df):
    t=df.groupby('method').sum(numeric_only=True)
    t['idf1']=2*t.idtp/(t.labels+t.det)
    t['macro']=df.groupby('method').idf1.mean()
    print(t[['idf1','macro','minority','ids','extra','stable_extra','multi','changes']].round(5).to_string())
def digest():
    return {p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['experiments/round10/relink.py','experiments/round10/study10.py','experiments/round9/evaluate9.py','experiments/round9/guard.py','experiments/round9/prepare.py']}
if __name__=='__main__':
    mode=sys.argv[1]
    chosen=None
    methods=variants
    if mode!='dev':
        lock=json.loads((dest/'locked.json').read_text())
        assert lock['files']==digest() and lock['test']==external
        chosen=lock['choice']
        methods=[chosen]
    clips={'dev':[s for s in seen if s not in ['M136','M139','M145']]+prev,'seen':seen+prev,'test':external}[mode]
    results=[]
    for s in clips:
        results.extend(run(s,methods,chosen))
        print(s,flush=True)
    df=pd.DataFrame(results)
    df.to_csv(dest/f'{mode}.csv',index=False)
    summarize(df)
    if mode=='dev':
        summarize(df[df['clip'].isin(prev)])
        summarize(df[df['clip'].isin(['M151','M157','M163','M170'])])
