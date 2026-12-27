from predict import *
import pandas as pd
def truth(s):
    a=json.loads((base/s/'Labels-GameState.json').read_bytes())
    lookup={i['image_id']:int(i['file_name'][:-4])-1 for i in a['images']}
    assert len(lookup)==750 and all(i['has_labeled_person'] for i in a['images'])
    rows=[]
    for b in a['annotations']:
        if b.get('attributes',{}).get('role')!='player':continue
        p=b['bbox_image'];t=b['bbox_pitch']
        x,y=p['x'],p['y']
        X,Y=x+p['w'],y+p['h']
        pos=[t['x_bottom_middle']+52.5,t['y_bottom_middle']+34] if t else [np.nan,np.nan]
        rows.append([lookup[b['image_id']],b['track_id'],int(b['attributes']['team']=='right'),x,y,X,Y,(x+X)/4,Y/2,*pos])
    d=pd.DataFrame(rows,columns='frame track_id team x1 y1 x2 y2 u v x_m y_m'.split())
    assert not d.duplicated(['frame','track_id']).any()
    return d.sort_values('frame').reset_index(drop=True)

def setup(s):
    gt=truth(s)
    H,log,good=geometry.calibrate(s,out,out)
    # Diagnostic reference mapping estimated solely from GSR annotated correspondences.
    ref=np.full_like(H,np.nan)
    gt['status']=['anchor' if f in good else 'bridge' if np.isfinite(H[f]).all() else 'unknown' for f in gt.frame]
    gt['geometry_m']=gt['ref_fit_m']=np.nan
    for f,p in gt.dropna(subset=['x_m']).groupby('frame'):
        uv=p[['u','v']].values
        xy=p[['x_m','y_m']].values
        if len(p)>=6 and cv.contourArea(cv.convexHull(uv.astype('f')))>2000:
            h=cv.findHomography(uv,xy,0)[0]
            if h is not None:
                e=np.linalg.norm(geometry.project(h,uv)-xy,axis=1)
                if np.max(e)<.05:
                    ref[f]=h
                    gt.loc[p.index,'ref_fit_m']=e
        if np.isfinite(H[f]).all():
            gt.loc[p.index,'geometry_m']=np.linalg.norm(geometry.project(H[f],uv)-xy,axis=1)
    np.save(out/f'{s}_ref.npy',ref)
    gt.to_csv(out/f'{s}_truth.csv',index=False)
    print(s,np.isfinite(H[:,0,0]).sum(),len(good),len(gt),gt.geometry_m.count(),gt.geometry_m.quantile([.5,.9]).values,gt.ref_fit_m.count(),flush=True)
if __name__=='__main__':
    for s in clips:setup(s)
