"""Standalone offline postprocessor for a C+V CSV plus aligned features and GMC."""
import argparse,sys
from pathlib import Path
sys.path[:0]=['experiments/round9','experiments/round10']
from guard import candidates,correct
from switches import repair,peaks,join,edges,np,pd

def apply(p,x,gmc):
    if p.empty or not p.index.equals(pd.RangeIndex(len(p))):raise ValueError('Expected nonempty table indexed from zero')
    if x.shape!=(len(p),518):raise ValueError('Expected 6 color and 512 OSNet values per row')
    if p.frame.min()<0 or p.frame.max()>=len(gmc) or gmc.shape[1:]!=(2,3) or not np.isfinite(gmc).all():raise ValueError('Invalid GMC or frame range')
    nine=correct(p,candidates(p,x,gmc),'motion')
    ten,_=join(nine,edges(p,nine,x,gmc),'global')
    result,cuts,links=repair(p,x,gmc,nine,peaks(p,nine,x),'both')
    return p.assign(base_id=p.track_id,motion_id=nine,r10_id=ten,track_id=result),cuts,links

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ['tracks','features','gmc','output']:parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    q,c,l=apply(pd.read_csv(args.tracks),np.load(args.features),np.load(args.gmc))
    q.to_csv(args.output,index=False,mode='x')
    print(len(c),'cuts and',len(l),'links')
