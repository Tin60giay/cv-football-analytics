from possession import *
import hashlib,sys
v2=Path('outputs/possession3')
masks=[m for m in range(32) if (not m&4 or m&2) and (not m&16 or m&8)]
def encode(d):
    return np.where(d.team==0,'A',np.where(d.team==1,'B',np.where(d.state=='duel','C','U')))

def score(b):
    g=b[b.ref!='?']
    r=g.pred.to_numpy();y=g.ref.to_numpy()
    f=[200*((r==k)&(y==k)).sum()/max(1,(r==k).sum()+(y==k).sum()) for k in 'ABC']
    return dict(macro=np.mean(f),A=f[0],B=f[1],C=f[2],dead_fp=((y=='D')&(r!='U')).sum(),
                live_unknown=((y!='D')&(r=='U')).sum(),wrong_team=(((y=='A')&(r=='B'))|((y=='B')&(r=='A'))).sum(),
                live_correct=(y==r).sum(),n=len(y))

def digest():
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__).parent/k for k in ['core.py','possession.py','evaluate.py']]+[v2/'audit.csv']}

def run(group,options,save=False):
    audit=pd.read_csv(v2/'audit.csv')
    samples=[];stats=[];events=[]
    for s in group:
        flags,raw=prepare(s)
        frames=audit[audit['clip']==s].copy()
        for m in [-1,*options]:
            d=pd.read_csv(v2/f'{s}.csv') if m<0 else predict(flags,raw,m)
            b=frames.assign(pred=encode(d)[frames.frame],mask=m,state=d.state.values[frames.frame])
            if m<0:assert (b.pred==b.V2).all()
            samples.append(b)
            stats.append(dict(clip=s,mask=m,assigned=(d.team>=0).sum(),duel=(d.state=='duel').sum(),
                              **{k:(d.state==k).sum() for k in ['restart','boundary','multiple']},**score(b)))
            if save and m==options[-1]:
                d.to_csv(dest/f'{s}.csv',index=False)
                for k in ['restart','boundary','multiple']:
                    z=(d.state==k).to_numpy()
                    for i,j in core.runs(z):
                        if z[i]:events.append([s,k,i,j-1,i/25,j/25,(j-i)/25])
    a=pd.concat(samples)
    scores=pd.DataFrame([dict(mask=m,**score(g)) for m,g in a.groupby('mask')])
    return a,pd.DataFrame(stats),scores,events

if __name__=='__main__':
    if 'dev' in sys.argv:
        a,b,r,_=run(clips[:4],masks)
        r.to_csv(dest/'dev.csv',index=False)
        b.to_csv(dest/'dev_clips.csv',index=False)
        choice=r[(r['mask']&11)==11].sort_values(['macro','dead_fp','wrong_team','mask'],ascending=[False,True,True,True]).iloc[0]
        (dest/'locked.json').write_text(json.dumps(dict(mask=int(choice['mask']),sha=digest()),indent=2))
        print(r.round(2).to_string(index=False),choice)
    else:
        cfg=json.loads((dest/'locked.json').read_text())
        assert digest()==cfg['sha']
        mask=cfg['mask']
        rows=[];points=[];totals=[];ev=[]
        for game,group in [(9,clips[:4]),(8,clips[4:])]:
            a,b,r,e=run(group,[0,mask&~8&~16,mask],True)
            points.append(a);rows.append(b);totals.append(r.assign(game=game));ev.extend(e)
        pd.concat(points).to_csv(dest/'audit.csv',index=False)
        d=pd.concat(rows);d.to_csv(dest/'clips.csv',index=False)
        t=pd.concat(totals);t.to_csv(dest/'scores.csv',index=False)
        pd.DataFrame(ev,columns='clip reason start last start_s end_s duration_s'.split()).to_csv(dest/'events.csv',index=False)
        print(t.round(2).to_string(index=False));print(d[d['mask']==mask].round(2).to_string(index=False))
