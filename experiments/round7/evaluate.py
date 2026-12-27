from diagnose import *
from keeper import GK,candidates,roles,teams
import hashlib,time
out=Path('outputs/round7')
fresh=['M067','M103','SNGS-053']
def score_clip(s,chosen=None):
    p=load(s)
    lab=feature(s,p)
    q=variants(p,lab)['consensus']
    if (root/f'{s}_consensus.csv').exists():
        prev=pd.read_csv(root/f'{s}_consensus.csv')
        assert q.cls.equals(prev.cls) and np.allclose(q.team,prev.team,equal_nan=True)
    z,t=candidates(p,q,lab,project(s,p))
    t.to_csv(out/f'{s}_tracks.csv')
    outputs={}
    for method,r in roles(p,q,z,t):
        team,side=teams(r,z,t)
        outputs[method]=(r,team,side)
        if chosen and method==chosen[0]:
            w=r.copy()
            w.loc[r.cls.eq(GK),'team']=team[chosen[1]][r.cls.eq(GK)]
            w['original_role']=p.cls
            w['round6_role']=q.cls
            w.to_csv(out/f'{s}_selected.csv',index=False)
    # Evaluation begins only after all predictions are fixed.
    g=gt(s)
    i,j=matched(g,p)
    a=g.loc[i].reset_index(drop=True)
    isg=a.cls.eq(GK).values
    target=a.team.eq('right').astype(int).values
    assert g.loc[g.cls.eq(GK),'team'].isin(['left','right']).all()
    rows=[]
    for m,(r,team,side) in outputs.items():
        row=evaluate(s,g,r,(i,j),m)
        b=r.loc[j].reset_index(drop=True)
        mask=(a.cls.eq('player')&b.cls.eq('player')&b.team.isin([0,1])&a.team.isin(['left','right'])).values
        assert mask.sum()>0
        flip=int((b.team.values[mask]!=target[mask]).mean()>.5)
        ok=isg&b.cls.eq(GK).values
        row.update(flip=flip,Gmatch=isg.sum(),Gprecision=ok.sum()/max(row['Gdet'],1),Grecall=ok.sum()/max(1,row['Ggt']))
        for k,y in team.items():
            vals=y.loc[j].values
            valid=ok&np.isin(vals,[0,1])
            row[k]=int((valid&(vals==(target^flip))).sum())
            row[k+'_assigned']=int(valid.sum())
        if chosen and m==chosen[0]:
            audit=a.copy()
            audit['pred_role']=b.cls
            audit['pred_id']=b.track_id
            audit['pred_team']=team[chosen[1]].loc[j].values
            audit['aligned_team']=np.where(audit.pred_team<0,'unknown',np.where(audit.pred_team==flip,'left','right'))
            audit[isg|b.cls.eq(GK)].to_csv(out/f'{s}_audit.csv',index=False)
        rows.append(row)
    return rows
def digest():
    return hashlib.sha256(Path('experiments/round7/keeper.py').read_bytes()).hexdigest()
if __name__=='__main__':
    name=sys.argv[1]
    chosen=None
    if name!='dev':
        rule=json.loads((out/'locked.json').read_text())
        assert digest()==rule['sha256']
        chosen=rule['method'],rule['team']
    rows=[]
    for s in sys.argv[2:]:
        while not (bench/f'{s}_tracks.csv').exists() and s not in legacy:time.sleep(4)
        if s in fresh:
            while not (bench/f'{s}_H.npy').exists():time.sleep(4)
            time.sleep(1)
        rows.extend(score_clip(s,chosen))
        a=pd.DataFrame(rows)
        a.to_csv(out/f'{name}.csv',index=False)
        print(s,flush=True)
    print(a[['clip','method','Ggt','Gdet','Gtp','Gf1','pixel','pitch','edge','median','combined','nearest','image']].round(3).to_string(index=False))
