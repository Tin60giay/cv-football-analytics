from evaluate import *
from segments import segment
def run(s):
    raw=load(s)
    v=feature(s,raw)
    q=variants(raw,v)['consensus']
    p=segment(raw,q,v,project(s,raw))
    p.to_csv(out/f'{s}_segments.csv',index=False)
    g=gt(s)
    i,j=matched(g,p)
    row=evaluate(s,g,p,(i,j),'segments')
    a,b=g.loc[i].reset_index(drop=True),p.loc[j].reset_index(drop=True)
    y=a.team.eq('right').astype(int)
    use=a.cls.eq('player')&b.cls.eq('player')&b.team.isin([0,1])
    flip=int((b.team[use]!=y[use]).mean()>.5)
    ok=a.cls.eq(GK)&b.cls.eq(GK)
    row['combined']=int((ok&(b.team==(y^flip))).sum())
    row['combined_assigned']=int((ok&b.team.isin([0,1])).sum())
    row['flip']=flip
    print(s,row['Ggt'],row['Gdet'],row['Gtp'],row['combined'],round(row['Gf1'],3))
    return row
if __name__=='__main__':
    sha=hashlib.sha256(Path('experiments/round7/segments.py').read_bytes()).hexdigest()
    assert sha==(out/'segments.sha256').read_text().strip().lower()
    results=[]
    for s in sys.argv[2:]:
        while not (out/f'{s}_selected.csv').exists():time.sleep(4)
        results.append(run(s))
        pd.DataFrame(results).to_csv(out/f'{sys.argv[1]}.csv',index=False)
