"""Robust image-space point and line refinement of existing NBJW anchors."""
import sys
sys.path.insert(0,'experiments/tactics4')
from geometry import cv,np,project,grid,sane,world,load_json,frames,Path
from scipy.optimize import least_squares
src=Path('outputs/bench5')
dest=Path('outputs/round8')
edges={1:(24,25),2:(5,25),3:(4,5),4:(26,27),5:(6,26),6:(6,7),
       13:(2,29),14:(28,30),15:(1,28),16:(3,30),17:(1,3),
       18:(20,21),19:(9,21),20:(8,9),21:(22,23),22:(10,22),23:(10,11)}

def fit(h,k,l):
    ids=[i for i in k if i not in (12,15,16,19)]
    if len(ids)<5:return
    xy=world[np.array(ids)-1]
    uv=np.array([[k[i]['x'],k[i]['y']] for i in ids])
    base=np.linalg.inv(h)
    keep=np.linalg.norm(project(base,xy)-uv,axis=1)<12
    if keep.sum()<5:return
    xy,uv=xy[keep],uv[keep]
    lines=[]
    for i,v in l.items():
        if i not in edges:continue
        a,b=np.array([[v[f'x_{j}'],v[f'y_{j}']] for j in (1,2)])
        if np.linalg.norm(a-b)<40:continue
        lines.append((edges[i],a,b))
    if not lines or np.ptp(xy[:,0])>30:return
    ends=world[np.array([r[0] for r in lines]).flatten()-1]
    obs=np.array([r[1:] for r in lines])
    ref=project(h,grid)
    def matrix(x):
        cx,cy,z,pan,tilt,roll,f=x
        a,b=np.cos(pan),np.sin(pan)
        c,d=np.cos(tilt),np.sin(tilt)
        u,v=np.cos(roll),np.sin(roll)
        R=np.array([[a,b,0],[-b*d,a*d,z*c],[b*c,-a*c,z*d]])
        return np.array([[f*u,-f*v,480],[f*v,f*u,270],[0,0,1]])@R@np.array([[1,0,-cx],[0,1,-cy],[0,0,1]])
    def residual(x):
        m=matrix(x)
        a,b=project(m,ends).reshape(-1,2,2).transpose(1,0,2)
        normal=(b-a)[:,::-1]*[1,-1]
        normal/=np.maximum(1e-6,np.linalg.norm(normal,axis=1,keepdims=True))
        err=((obs-a[:,None,:])*normal[:,None,:]).sum(2)
        return np.r_[(project(m,xy)-uv).ravel(),err.ravel(),(x[:3]-[52.5,100,20])/[1.5,12,6],x[5]/.006]
    tx,ty=project(h,[[480,270]])[0]
    pan=np.arctan2(tx-52.5,100-ty)
    tilt=np.arctan2(20,np.hypot(tx-52.5,100-ty))
    initial=[52.5,100,20,pan,tilt,0,1300]
    r=least_squares(residual,initial,loss='soft_l1',f_scale=3,x_scale='jac',max_nfev=50)
    if np.median(np.abs(r.fun))>4 or r.x[-1]<400:return
    p=project(np.linalg.inv(matrix(r.x)),grid)
    if sane(p) and np.max(np.linalg.norm(p-ref,axis=1))<20:return p-ref

def run(s,solver=fit,folder='.'):
    target=dest/folder
    target.mkdir(exist_ok=True,parents=True)
    H=np.load(src/f'{s}_H.npy')
    kp,ls=[load_json(src/f'{s}_SV_{name}.json') for name in ('kp','lines')]
    shifts={}
    for f,k,l in zip(frames,kp,ls,strict=True):
        if np.isfinite(H[f]).all():
            delta=solver(H[f],k,l)
            if delta is not None:shifts[f]=delta
    refined=H.copy()
    for f,h in enumerate(H):
        if not np.isfinite(h).all():continue
        group=[v for t,v in shifts.items() if abs(t-f)<=12]
        if len(group)<3:continue
        delta=np.median(group,axis=0)
        if np.median(np.linalg.norm(group-delta,axis=2))>1.5:continue
        p=project(h,grid)+delta
        if sane(p):refined[f]=cv.findHomography(grid,p,0)[0]
    np.save(target/f'{s}_H.npy',refined)
    print(s,len(shifts),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:run('SNGS-'+s)
