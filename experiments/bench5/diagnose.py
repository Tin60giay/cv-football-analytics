from metrics import *
s='SNGS-052'
df=pd.read_csv(out/'matches.csv')
gt=df[(df['clip']==s)&df.in_scope]
q=pd.read_csv(out/f'{s}_tracks.csv')
rows=[]
for i in range(0,750,10):
    with np.load(out/f'{s}_{i}.npz') as z:
        for j,k in enumerate(z.files):
            f=i+j
            g=gt[gt.frame==f]
            t=q[q.frame==f]
            for name,boxes,classes in [('detector',z[k][:,:4],np.array(['player','goalkeeper','referee'])[z[k][:,5].astype(int)]),
                    ('track',t[['x1','y1','x2','y2']].values,t.cls.values)]:
                a=g[['x1','y1','x2','y2']].values[:,None,:];b=boxes[None]
                inter=(np.minimum(a[:,:,2:],b[:,:,2:])-np.maximum(a[:,:,:2],b[:,:,:2])).clip(0).prod(2)
                area=lambda x:(x[:,:,2:]-x[:,:,:2]).prod(2)
                iou=inter/(area(a)+area(b)-inter)
                for team,v in zip(g.team,iou):
                    rows.append([name,team,classes[v.argmax()] if len(v) and v.max()>=.5 else 'miss'])
r=pd.DataFrame(rows,columns=['stage','team','best_class'])
a=pd.crosstab([r.stage,r.team],r.best_class)
print(a)
a.to_csv(out/'diagnosis052.csv')
