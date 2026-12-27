from detectors import *
def labels(s,files):
    if s.startswith('SNGS'):
        g=gt(s)
        g=g[g.frame%25==0].copy()
        g.frame//=25
        return g
    rows=[]
    for f,p in enumerate(files):
        h,w=cv.imread(str(p)).shape[:2]
        for line in p.with_suffix('.txt').read_text().splitlines():
            if not line.strip():continue
            k,x,y,a,b=map(float,line.split())
            if k==0:continue
            rows.append([f,['ball','goalkeeper','player','referee'][int(k)],None,(x-a/2)*w,(y-b/2)*h,(x+a/2)*w,(y+b/2)*h])
    return pd.DataFrame(rows,columns=['frame','cls','team',*box])
if __name__=='__main__':
    rows=[]
    for s,files in sources():
        g=labels(s,files)
        for tag in ['v8','11m','v7']:
            path=root/f'det_{tag}_{s}.csv'
            if not path.exists():continue
            p=pd.read_csv(path)
            p['team']=-1
            p['track_id']=np.arange(len(p))
            idx=matched(g,p)
            methods={tag:p}
            if tag=='v8':
                # No ReID in sparse data. Only consume the chroma branch.
                lab=p[['L','a','b','mL','ma','mb']].values
                vec=np.c_[lab,lab]
                methods['sparse']=variants(p,vec,len(files))['consensus']
            for name,q in methods.items():
                r=evaluate(s,g,q,idx,name)
                r.pop('team_ok');r.pop('team_recall')
                r['n']=len(files)
                rows.append(r)
    a=pd.DataFrame(rows)
    a.to_csv(root/'detection.csv',index=False)
    print(a[a['clip'].str.startswith('SNGS')][['clip','method','Pf1','Rf1','PtoR','RtoP']].round(3))
    b=a[~a['clip'].str.startswith('SNGS')]
    print(b.groupby('method')[['Pgt','Pdet','Ptp','Rgt','Rdet','Rtp','PtoR','RtoP','n']].sum())
    print(b.pivot(index='clip',columns='method',values='PtoR'))
