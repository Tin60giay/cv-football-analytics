from refine import *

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
    if not lines:return
    ends=world[np.array([r[0] for r in lines]).flatten()-1]
    obs=np.array([r[1:] for r in lines])
    ref=project(h,grid)
    def matrix(x):
        return np.append(x,1).reshape(3,3)
    def residual(x):
        m=matrix(x)
        a,b=project(m,ends).reshape(-1,2,2).transpose(1,0,2)
        normal=(b-a)[:,::-1]*[1,-1]
        normal/=np.maximum(1e-6,np.linalg.norm(normal,axis=1,keepdims=True))
        err=((obs-a[:,None,:])*normal[:,None,:]).sum(2)
        return np.r_[(project(m,xy)-uv).ravel(),err.ravel(),(project(m,ref)-grid).ravel()*.025]
    r=least_squares(residual,(base/base[2,2]).ravel()[:-1],loss='soft_l1',f_scale=3,x_scale='jac',max_nfev=30)
    p=project(np.linalg.inv(matrix(r.x)),grid)
    if sane(p) and np.max(np.linalg.norm(p-ref,axis=1))<20:return p-ref

if __name__=='__main__':
    for s in sys.argv[1:]:run('SNGS-'+s,fit,'lines')
