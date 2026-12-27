import sys
sys.path.insert(0,'experiments/round6')
from roles import *
import cv2 as cv
def project(s,p):
    path=Path('outputs/tactics4')/f'{s[1:]}_H.npy' if s in legacy else bench/f'{s}_H.npy'
    H=np.load(path)
    xy=np.c_[(p.x1+p.x2)/4,p.y2/2,np.ones(len(p))]
    q=np.einsum('ijk,ik->ij',H[p.frame.values],xy)
    pos=q[:,:2]/q[:,2:]
    pos[(np.abs(pos-[52.5,34])>[58,39]).any(axis=1)]=np.nan
    return pos
if __name__=='__main__':
    for s in dev:
        p=load(s);q=pd.read_csv(root/f'{s}_consensus.csv')
        p['x'],p['y']=project(s,p).T
        g=gt(s);i,j=matched(g,p)
        p['isg']=False
        p.loc[j,'isg']=g.loc[i,'cls'].eq('goalkeeper').values
        p['g']=p.cls.eq('goalkeeper')
        p['team']=q.team
        vec=feature(s,p)
        p[['L','a','b']]=vec[:,:3]
        a=p.groupby('track_id').agg(n=('frame','size'),hit=('isg','sum'),votes=('g','sum'),x=('x','median'),y=('y','median'),L=('L','median'),a=('a','median'),b=('b','median'),team=('team','median'))
        print(s,g[g.cls=='goalkeeper'].team.value_counts().to_dict(),p.isg.sum())
        print(a[(a.hit>0)|(a.votes>5)|(a.n>300)].round(1).to_string())
