from refine import *
import json,pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0,'experiments/round7')
from diagnose import project as feet, archive

def circle():
    s='SNGS-091'
    a=json.loads(Path(f'datasets/bench5/{s}/Labels-GameState.json').read_bytes())
    ids={i['image_id']:int(i['file_name'][:-4])-1 for i in a['images']}
    g=pd.read_csv(src/f'{s}_truth.csv')
    H=[np.load(d/f'{s}_H.npy') for d in (src,dest)]
    angle=np.linspace(0,2*np.pi,2048)
    ring=np.c_[np.cos(angle),np.sin(angle)]*9.15+[52.5,34]
    rows=[]
    for b in a['annotations']:
        label=b.get('lines',{}).get('Circle central')
        f=ids[b['image_id']]
        if not label or f>=150 or not np.isfinite(H[0][f]).all():continue
        points=np.array([[p['x']*960,p['y']*540] for p in label])
        t=g[g.frame==f].dropna(subset=['x_m','y_m'])
        if len(t)<6:continue
        xy=t[['x_m','y_m']].values
        uv=t[['u','v']].values
        m=cv.findHomography(xy,uv,0)[0]
        if m is None:continue
        err=np.linalg.norm(project(m,xy)-uv,axis=1)
        if f==107:
            im=cv.imread('outputs/round8/frame107.jpg')
            canvas=[]
        for name,h in zip(['base','refined','foot_fit'],[np.linalg.inv(z[f]) for z in H]+[m]):
            curve=project(h,ring)
            gap=cKDTree(curve).query(points)[0]
            rows.append([f,name,len(t),np.median(err),len(points),np.median(gap)])
            if f==107:
                img=im.copy()
                cv.polylines(img,[curve.round().astype('i')],True,(255,50,255),2,cv.LINE_AA)
                for x,y in points:cv.circle(img,(round(x),round(y)),2,(0,230,255),-1)
                tile=cv.resize(img[245:425,680:],(420,270))
                cv.putText(tile,f'{name}  {np.median(gap):.1f} px',(10,25),0,.65,(255,255,255),2)
                canvas.append(tile)
        if f==107:cv.imwrite(str(dest/'circle.jpg'),np.hstack(canvas))
    d=pd.DataFrame(rows,columns='frame method players foot_fit_px points circle_px'.split())
    d.to_csv(dest/'circle.csv',index=False)
    print(d.groupby('method').circle_px.describe(),d[d.frame==107])
    print(d[d.foot_fit_px<2].groupby('method').circle_px.describe())
def corners():
    rows=[]
    for path in sorted(Path('outputs/round7').glob('*_segments.csv')):
        s=path.name.split('_')[0]
        p=pd.read_csv(path)
        p['x'],p['y']=feet(s,p).T
        players=p[(p.cls=='player')&p.team.isin([0,1])].copy()
        for end in [0,105]:
            near=players[(players.x-end).abs()<18]
            crowd=near[near.y.between(14,54)].groupby('frame').size()
            kicks=near[np.hypot(near.x-end,np.minimum(near.y.abs(),(68-near.y).abs()))<=3.5]
            kicks=kicks[kicks.frame.map(crowd)>=8]
            for (tid,team),v in kicks.groupby(['track_id','team']):
                blocks=v.groupby(v.frame.diff().gt(3).cumsum())
                block=max((q for _,q in blocks),key=len)
                if len(block)<10:continue
                keeper=p[(p.cls=='goalkeeper')&((p.x-end).abs()<25)&p.team.isin([0,1])]
                vote=keeper.team.median()
                rows.append([s,end,tid,block.frame.min(),block.frame.max(),len(block),team,1-team,vote])
    d=pd.DataFrame(rows,columns='clip end id start stop frames taker defense v7'.split())
    d.to_csv(dest/'corners.csv',index=False)
    decisions=[]
    for (clip,end),q in d.groupby(['clip','end']):
        choices=q.defense.unique()
        defense=choices[0] if len(choices)==1 else -1
        status='ambiguous' if defense<0 else ('agree' if defense==q.v7.iloc[0] else 'review')
        decisions.append([clip,end,defense,status])
    pd.DataFrame(decisions,columns=['clip','end','defense','status']).to_csv(dest/'direction.csv',index=False)
    print(decisions)
def kits():
    rows=[]
    for s in ['116','117','118','119']:
        n='SNMOT-'+s
        g=archive.gt(n)
        line=[]
        for k in ['player left','player right','goalkeeper left','goalkeeper right']:
            p=g[(g.cls+' '+g.team)==k]
            for f in [0,300]:
                if p.empty:
                    line.append(np.zeros((120,90,3),np.uint8))
                    continue
                b=p.assign(delta=(p.frame-f).abs()).sort_values(['delta','h'],ascending=[True,False]).iloc[0]
                im=archive.image(n,int(b.frame))
                a=cv.resize(im[max(0,b.y):b.y2,max(0,b.x):b.x2],(90,120))
                cv.putText(a,s,(2,16),0,.5,(0,255,255))
                line.append(a)
        rows.append(np.hstack(line))
    cv.imwrite(str(dest/'kits.jpg'),np.vstack(rows))
    cv.imwrite(str(dest/'corner.jpg'),cv.imread('datasets/bench5/M116/img1/000155.jpg',17))
if __name__=='__main__':
    cv.imwrite(str(dest/'frame107.jpg'),cv.imread('datasets/bench5/SNGS-091/img1/000108.jpg',17),[1,99])
    circle()
    corners()
    kits()
