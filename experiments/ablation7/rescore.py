from study import *
def rescore(n,tag):
    folder=root/str(n)
    f=folder/(tag+'_scores.csv')
    while not f.exists():time.sleep(3)
    old=pd.read_csv(f)
    gt=truth(n)
    new=old.copy()
    for method in 'ABCDEF':
        q=pd.read_csv(folder/f'{tag}_{method}.csv.gz',float_precision='round_trip')
        for pitch in [0,1]:
            r=q[q.keep] if pitch else q
            if not pitch or len(r)!=len(q):measures=list(evaluate(r,gt))
            for vote,m in enumerate(measures):
                for key,value in m.items():
                    new.loc[(new.method==method)&(new.vote==vote)&(new.pitch==pitch),key]=value
    diff=(old.select_dtypes('number')-new.select_dtypes('number')).abs().max()
    print(n,tag,diff[diff>1e-9].to_dict(),flush=True)
    if (diff>1e-9).any():
        old.to_csv(folder/(tag+'_initial.csv'),index=False)
        new.to_csv(f.with_suffix('.tmp'),index=False)
        f.with_suffix('.tmp').replace(f)
if __name__=='__main__':
    for n in [139,151,157,163,170,136,145]:
        rescore(n,sys.argv[1])
