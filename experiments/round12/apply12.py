"""Apply the frozen pair correction to round 11 output, no labels."""
from trajectory import proposals,resolve,np,pd
import argparse
from pathlib import Path

def apply(p,x,gmc):
    if x.shape!=(len(p),518):raise ValueError('Feature rows must match tracks')
    if gmc.shape[1:]!=(2,3) or not np.isfinite(gmc).all() or p.frame.min()<0 or p.frame.max()>=len(gmc):
        raise ValueError('Invalid frame range or camera transforms')
    e=proposals(p,x,gmc)
    ids,actions=resolve(p,e,'multi10')
    return p.assign(r11_id=p.track_id,track_id=ids),actions

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ['tracks','features','gmc','output']:parser.add_argument(name,type=Path)
    args=parser.parse_args()
    q,a=apply(pd.read_csv(args.tracks),np.load(args.features),np.load(args.gmc))
    q.to_csv(args.output,index=False,mode='x')
    print(len(a),'swaps')
