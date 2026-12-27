from predict import *
import pandas as pd
from nbjw_calib.utils.utils_heatmap import complete_keypoints

def markings():
    lines={'Side line top':[(0,0),(105,0)],'Side line bottom':[(0,68),(105,68)],
           'Middle line':[(52.5,0),(52.5,68)]}
    for side,x,sign in [('left',0,1),('right',105,-1)]:
        lines['Side line '+side]=[(x,0),(x,68)]
        for name,w,y in [('Big',16.5,13.84),('Small',5.5,24.84)]:
            pre=name+' rect. '+side+' '
            X=x+sign*w
            lines[pre+'main']=[(X,y),(X,68-y)]
            for t,b in [('top',y),('bottom',68-y)]:lines[pre+t]=[(x,b),(X,b)]
        theta=np.linspace(-np.arccos(5.5/9.15),np.arccos(5.5/9.15),151)
        lines['Circle '+side]=np.c_[x+sign*(11+9.15*np.cos(theta)),34+9.15*np.sin(theta)]
    t=np.linspace(0,2*np.pi,501)
    lines['Circle central']=np.c_[52.5+9.15*np.cos(t),34+9.15*np.sin(t)]
    return lines
def score():
    c=Cal()
    k=geometry.load_json(out/'cal_SV_kp.json')
    l=geometry.load_json(out/'cal_SV_lines.json')
    ext=complete_keypoints(k,l,960,540)
    model=markings()
    rows=[]
    for name,a,b in zip(c.names,k,ext,strict=True):
        gt=json.loads(c.z.read(name[:-4]+'.json'))
        fit=geometry.fit(a) or geometry.fit(b)
        if fit:
            H=cv.findHomography(fit[0],geometry.grid,0)[0]
        for key,points in gt.items():
            if key not in model:continue
            for p in points:
                uv=np.array([p['x']*960,p['y']*540])
                e=np.nan
                if fit:
                    q=geometry.project(H,model[key])
                    d=np.diff(q,axis=0)
                    r=uv-q[:-1]
                    t=((r*d).sum(1)/(d*d).sum(1).clip(1e-10)).clip(0,1)
                    e=np.linalg.norm(r-d*t[:,None],axis=1).min()
                rows.append([name,key,*uv,e])
    df=pd.DataFrame(rows,columns=['image','line','u','v','px'])
    df.to_csv(out/'cal_points.csv',index=False)
    print('images',len(c.names),df.image.nunique(),df.dropna().image.nunique())
    print('points',len(df),df.px.count(),df.px.quantile([.5,.9]))
    for r in [5,10,20]:print(r,(df.px.dropna()<=r).mean(),(df.px<=r).mean())
    print(df.groupby('image').px.median().nlargest(4))
if __name__=='__main__':score()
