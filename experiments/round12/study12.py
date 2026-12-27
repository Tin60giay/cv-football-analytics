from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,'experiments/round11')
import study11 as prev
from apply11 import apply
from trajectory import *

out=Path('outputs/round12')
data=Path('datasets/round12')
test=['v_1yHWGw8DH4A_c029','v_HdiyOtliFiw_c010']
seen=prev.past+prev.new
dev=[s for s in seen if s not in ['M136','M139','M145']]
modes=['speed','acc','field','hybrid','loose','balanced','strict','multi10','multi20','multi30','multi40']

def inputs(s):
    H=None
    if s in test:
        base=pd.read_csv(out/f'{s}_tracks.csv')
        x=np.load(out/f'{s}_feature.npy')
        g=np.load(out/f'gmc{s}.npy')
        p=apply(base,x,g)[0]
    else:
        p=pd.read_csv(prev.root/f'{s}_final.csv')
        _,x,g=prev.read(s)
        name=s[1:] if s in prev.old9.legacy else s
        path=Path('outputs/tactics4' if s in prev.old9.legacy else 'outputs/bench5')/f'{name}_H.npy'
        if path.exists():H=np.load(path)
    return p,x,g,H

def truth(s):
    if s not in test:return prev.truth(s)
    a=pd.read_csv(data/s/'gt/gt.txt',header=None)
    assert a[6].eq(1).all() and a[7].eq(1).all()
    return pd.DataFrame(dict(frame=a[0]-1,gt_id=a[1],x1=a[2],y1=a[3],x2=a[2]+a[4],y2=a[3]+a[5]))

def evaluate(s,methods,save):
    p,x,g,H=inputs(s)
    e=proposals(p,x,g,H)
    preds={'base':p.base_id,'r11':p.track_id}
    sizes={'base':0,'r11':0}
    for m in methods:
        preds[m],actions=resolve(p,e,m)
        sizes[m]=len(actions)
    if save:
        e.to_csv(out/f'{s}_proposals.csv',index=False)
        actions.to_csv(out/f'{s}_actions.csv',index=False)
        q=p.assign(r11_id=p.track_id,track_id=preds[m])
        q.to_csv(out/f'{s}_final.csv',index=False)
    gt=truth(s)
    n,a,b=prev.matches(p,gt)
    rows=[]
    for mode,v in preds.items():
        z=prev.score(v,n+len(gt),a,b)
        extra=(prev.table(b[0],v.values[b[1]])>0).sum()-len(np.unique(b[0]))
        rows.append(dict(clip=s,method=mode,labels=len(gt),det=n,extra=extra,actions=sizes[mode],**z))
    return rows

def digest():
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('experiments')/n for n in ['round12/study12.py','round12/trajectory.py','round12/prepare12.py','round11/apply11.py','round11/switches.py','round10/relink.py','round9/guard.py','round9/evaluate9.py']]}
if __name__=='__main__':
    mode=sys.argv[1]
    if mode!='dev':
        cfg=json.loads((out/'locked.json').read_text())
        assert cfg['digest']==digest() and cfg['test']==test
        modes=[cfg['choice']]
    rows=[]
    for s in dict(dev=dev,seen=seen,test=test)[mode]:
        rows.extend(evaluate(s,modes,mode!='dev'))
        print(s,flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(out/f'{mode}.csv',index=False)
    for d in [df,df[df['clip'].isin(prev.new)]]:
        if d.empty:continue
        a=d.groupby('method').sum(numeric_only=True)
        a['idf1']=2*a.idtp/(a.labels+a.det)
        a['macro']=d.groupby('method').idf1.mean()
        print(a[['actions','idf1','macro','minority','extra','changes']].round(5).to_string())

