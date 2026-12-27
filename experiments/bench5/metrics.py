from truth import *
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import jensenshannon
from draw import heat
XY=['x_m','y_m']
def positions(s,track_path=None):
    gt=pd.read_csv(out/f'{s}_truth.csv')
    d=pd.read_csv(track_path or out/f'{s}_tracks.csv')
    d=d[d.cls=='player'].copy().reset_index(drop=True)
    d['u']=(d.x1+d.x2)/4
    d['v']=d.y2/2
    d['x_m']=d['y_m']=np.nan
    H=np.load(out/f'{s}_H.npy')
    pairs=[]
    groups={f:g for f,g in gt.groupby('frame')}
    for f,p in d.groupby('frame'):
        if np.isfinite(H[f]).all():
            xy=geometry.project(H[f],p[['u','v']].values)
            valid=((xy>=0)&(xy<=[105,68])).all(1)&(p.v.values<538)
            d.loc[p.index[valid],XY]=xy[valid]
        if f not in groups:continue
        g=groups[f]
        cols=['x1','y1','x2','y2']
        a=g[cols].values[:,None,:];b=p[cols].values[None,:,:]
        inter=(np.minimum(a[:,:,2:],b[:,:,2:])-np.maximum(a[:,:,:2],b[:,:,:2])).clip(0).prod(2)
        area=lambda z:(z[:,:,2:]-z[:,:,:2]).prod(2)
        iou=inter/(area(a)+area(b)-inter)
        # Prefer cardinality above threshold, then maximum total IoU.
        for i,j in zip(*linear_sum_assignment(-iou-100*(iou>=.5))):
            if iou[i,j]>=.5:pairs.append((g.index[i],p.index[j],iou[i,j]))
    gi,di,v=map(np.array,zip(*pairs))
    t=d.team.values[di]
    known=np.isin(t,[0,1])
    flip=int(np.mean(t[known]!=gt.team.values[gi][known])>.5)
    d['team']=np.where(d.team.isin([0,1]),np.abs(d.team-flip),-1)
    gt['pred_id']=gt['pred_x']=gt['pred_y']=gt['pred_team']=gt['iou']=np.nan
    gt.loc[gi,['pred_id','pred_x','pred_y','pred_team']]=d.loc[di,['track_id',*XY,'team']].values
    gt.loc[gi,'iou']=v
    gt['error']=np.linalg.norm(gt[['pred_x','pred_y']].values-gt[XY].values,axis=1)
    gt['foot_delta']=np.nan
    for f,q in gt.dropna(subset=['error']).groupby('frame'):
        gt.loc[q.index,'foot_delta']=np.linalg.norm(geometry.project(H[f],q[['u','v']].values)-q[['pred_x','pred_y']].values,axis=1)
    gt['in_scope']=gt.x_m.between(0,105)&gt.y_m.between(0,68)
    gt['clip']=s
    d['clip']=s
    print(s,'flip',flip,'team accuracy',np.mean(gt.team.values[gi]==d.team.values[di]),flush=True)
    return gt,d

def shape(a):
    if not 4<=len(a)<=10:return None
    hull=cv.convexHull(a.astype('f'))
    return a.mean(0),np.ptp(a,axis=0),hull,cv.contourArea(hull)
def compare(s,gt,d,destination=out):
    g=gt[gt.in_scope].copy()
    d=d[d.team.isin([0,1])].dropna(subset=XY)
    d=d[d.groupby(['frame','team']).frame.transform('size')<=10]
    maps=[];stats=[];fields={}
    groups={k:v[XY].values for k,v in d.groupby(['frame','team'])}
    for (f,team),v in g.groupby(['frame','team']):
        p=groups.get((f,team),[])
        a=shape(v[XY].values);b=shape(p)
        row=dict(clip=s,frame=f,team=team,n_gt=len(v),n_pred=len(p),eligible=a is not None,reported=b is not None)
        if a and b:
            inter=cv.intersectConvexConvex(a[2],b[2])[0]
            row.update(center=np.linalg.norm(a[0]-b[0]),depth=abs(a[1][0]-b[1][0]),width=abs(a[1][1]-b[1][1]),
                       area=abs(a[3]-b[3]),hull_iou=inter/(a[3]+b[3]-inter),area_gt=a[3],area_pred=b[3],
                       gt_x=a[0][0],gt_y=a[0][1],pr_x=b[0][0],pr_y=b[0][1])
        stats.append(row)
    for team in (0,1):
        a=g[g.team==team];b=d[d.team==team]
        for sigma in [0,8]:
            def density(t):
                if sigma:return heat(t).astype(float)
                return np.histogram2d(t.y_m,t.x_m,bins=[14,21],range=[[0,68],[0,105]])[0]
            A=density(a);B=density(b)
            A/=A.sum();B/=B.sum()
            if sigma:fields[f'g{team}']=A;fields[f'p{team}']=B
            maps.append(dict(clip=s,team=team,mode='demo' if sigma else 'grid',gt=len(a),pred=len(b),
                overlap=np.minimum(A,B).sum(),jsd=jensenshannon(A.ravel(),B.ravel(),base=2)**2,
                pearson=np.corrcoef(A.ravel(),B.ravel())[0,1]))
    np.savez(destination/f'{s}_heat.npz',**fields)
    return stats,maps

def report(g,d,a,m):
    rows=[]
    for s in [*clips,'ALL']:
        sub=lambda df:df if s=='ALL' else df[df['clip']==s]
        t=sub(g);p=sub(d);r=sub(a)
        z=t[t.in_scope];e=z.error.dropna()
        n=p.x_m.count()
        cent=r.dropna().set_index(['clip','frame','team'])
        q=cent[['gt_x','gt_y','pr_x','pr_y']]
        sides=[q[q.index.get_level_values('team')==i].droplevel('team') for i in (0,1)]
        diff=(sides[0]-sides[1]).dropna()
        gap=np.abs(np.linalg.norm(diff.values[:,:2],axis=1)-np.linalg.norm(diff.values[:,2:],axis=1))
        row=dict(clip=s,gt=len(z),pred=n,matched=len(e),coverage=len(e)/len(z),precision=len(e)/n,
                 geometry_med=z.geometry_m.median(),geometry_p90=z.geometry_m.quantile(.9),
                 mean=e.mean(),median=e.median(),rmse=np.sqrt((e**2).mean()),p90=e.quantile(.9),
                 team_correct=(z.loc[e.index,'team']==z.loc[e.index,'pred_team']).mean(),
                 eligible=r.eligible.sum(),both=r.center.count(),gap_frames=len(gap),gap_mae=gap.mean() if len(gap) else np.nan)
        for radius in [.5,1,2,3,5]:
            row[f'acc{radius}']=(e<=radius).mean()
            row[f'recall{radius}']=(z.error<=radius).mean()
        for k in ['width','depth','center','area','hull_iou']:
            row[k]=r[k].mean()
            row[k+'_p90']=r[k].quantile(.9)
        rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(out/'summary.csv',index=False)
    print(df.T.round(4).to_string())
    print(m.round(4).to_string(index=False))
if __name__=='__main__':
    results=[];stats=[];maps=[]
    for s in clips:
        gt,d=positions(s)
        results.append((gt,d))
        r,m=compare(s,gt,d)
        stats+=r;maps+=m
    g,d=[pd.concat(c,ignore_index=True) for c in zip(*results)]
    a=pd.DataFrame(stats);m=pd.DataFrame(maps)
    for k,df in zip(['matches','players','shape','heat'],[g,d,a,m]):df.to_csv(out/f'{k}.csv',index=False)
    report(g,d,a,m)
