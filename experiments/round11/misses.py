"""Inspect sustained changes inside tracks, after predictions have been frozen."""
from study11 import *
def inspect(s):
    p=pd.read_csv(root/f'{s}_final.csv')
    g=truth(s)
    _,_,(a,b)=matches(p,g)
    p['label']=pd.Series(a,index=b)
    ev=pd.read_csv(root/f'{s}_peaks.csv')
    rows=[]
    for tid,q in p.groupby('r10_id'):
        q=q.sort_values('frame')
        f=q.frame.to_numpy()
        gt=q.label.to_numpy()
        valid=np.isfinite(gt[:-1])&np.isfinite(gt[1:])&(gt[:-1]!=gt[1:])&(np.diff(f)==1)
        for k in np.flatnonzero(valid)+1:
            t=f[k]
            before=gt[max(0,k-10):k]
            after=gt[k:k+10]
            if (before==gt[k-1]).sum()<6 or (after==gt[k]).sum()<6:continue
            seg=q.motion_id.iat[k]
            cand=ev[(ev.segment==seg)&((ev.frame-t).abs()<=4)].sort_values('dist')
            if q.motion_id.iat[k-1]!=seg:reason='round10_join'
            elif q.track_id_raw.iat[k-1]!=q.track_id_raw.iat[k]:reason='raw_boundary'
            elif cand.empty:reason='no_nearby_peak'
            else:
                v=cand.iloc[-1]
                reason='weak' if v.dist<.24 or v.far<.192 else ('no_handoff' if not v.handoff else 'other')
            rows.append([s,t,tid,seg,int(gt[k-1]),int(gt[k]),reason,q.track_id.iat[k-1]!=q.track_id.iat[k]])
    return rows
if __name__=='__main__':
    df=pd.DataFrame([r for s in [external[0],*new] for r in inspect(s)],columns='clip frame r10_id motion_id before after diagnostic separated'.split())
    df.to_csv(root/'sustained.csv',index=False)
    print(df.to_string(index=False))
