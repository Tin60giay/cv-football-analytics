"""Coordinates in metres on a 105 x 68 reference pitch. Image size 960 x 540."""
from data4 import *
import json
from nbjw_calib.utils.utils_calib import keypoint_world_coords_2D, keypoint_aux_world_coords_2D
world = np.array(keypoint_world_coords_2D+keypoint_aux_world_coords_2D)+[52.5,34]
grid = np.float64([[x,y] for y in (230,330,430) for x in (120,480,840)])

def project(h,xy):
    return cv.perspectiveTransform(np.float64(xy).reshape(1,-1,2),h)[0]

def sane(p):
    a = p.reshape(3,3,2)
    dx = np.diff(a[:,:,0],axis=1)
    dy = np.diff(a[:,:,1],axis=0)
    return (np.isfinite(a).all() and dx.min()>2 and dx.max()<50 and dy.min()>1
            and dy.max()<75 and -6<a[1,1,0]<111 and -10<a[1,1,1]<78
            and np.ptp(a[1,:,1])<32 and dx.max()<dx.min()*4)

def fit(k):
    ids = [i for i in k if i not in (12,15,16,19)]
    if len(ids)<5: return None
    src = world[np.array(ids)-1]
    dst = np.float64([[k[i]['x'],k[i]['y']] for i in ids])
    h,mask = cv.findHomography(src,dst,cv.RANSAC,6)
    if h is None or abs(np.linalg.det(h))<1e-9: return None
    ok = mask.ravel().astype(bool)
    if ok.sum()<max(5,len(ids)*.55) or cv.contourArea(cv.convexHull(dst[ok].astype('f')))<3200: return None
    p = project(np.linalg.inv(h),grid)
    if not sane(p): return None
    err = np.linalg.norm(project(h,src[ok])-dst[ok],axis=1)
    return p,int(ok.sum()),float(np.median(err))

def load_json(path):
    return [{int(i):v for i,v in k.items()} for k in json.loads(path.read_text())]

def calibrate(s, out=out, gmc_dir=out.parent/'ablation7'):
    kp = load_json(out/f'{s}_SV_kp.json')
    line = out/f'{s}_SV_lines.json'
    if line.exists():
        from nbjw_calib.utils.utils_heatmap import complete_keypoints
        ext = complete_keypoints(kp,load_json(line),960,540)
    else: ext = kp
    g = np.load(gmc_dir/f'gmc{s}.npy').copy()
    g[:,:,2] /= 2
    G = np.tile(np.eye(3),(750,1,1))
    for f in range(1,750): G[f,:2] = g[f]@G[f-1]
    raw,log = {},[]
    for f,k,e in zip(frames,kp,ext,strict=True):
        a = fit(k)
        b = a or fit(e)
        log.append((s,f,len(k),bool(a),bool(b),*(b[1:] if b else (0,np.nan))))
        if b: raw[f] = cv.findHomography(grid,b[0],0)[0]@G[f]
    # Check agreement in a common camera view. Never extrapolate beyond anchors.
    inv = np.linalg.inv(G)
    def at(t,f): return project(raw[t]@inv[f],grid)
    def dist(a,b): return np.median(np.linalg.norm(a-b,axis=1))
    good = {}
    for f in raw:
        near = [at(t,f) for t in raw if abs(f-t)<=10]
        med = np.median(near,axis=0)
        group = [x for x in near if dist(x,med)<2.0]
        if len(group)>=2 and dist(at(f,f),med)<2 and sane(med):
            good[f] = cv.findHomography(grid,np.mean(group,axis=0),0)[0]@G[f]
    H = np.full((750,3,3),np.nan)
    for f in good: H[f] = good[f]@inv[f]
    for i,j in zip(good,list(good)[1:]):
        if j-i>15 or dist(project(H[i],grid),project(good[j]@inv[i],grid))>3: continue
        for f in range(i+1,j):
            a,b = [project(good[t]@inv[f],grid) for t in (i,j)]
            p = a+(b-a)*(f-i)/(j-i)
            if sane(p): H[f] = cv.findHomography(grid,p,0)[0]
    np.save(out/f'{s}_H.npy',H)
    return H,log,good

