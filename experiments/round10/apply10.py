"""Apply the selected postprocessor without ground truth, from the project root."""
import sys,argparse
from pathlib import Path
sys.path.insert(0,'experiments/round9')
from guard import candidates,correct
from relink import edges,join,np,pd

def apply(p,feat,gmc):
    if not p.index.equals(pd.RangeIndex(len(p))):raise ValueError('Expected consecutive row indices')
    if feat.shape!=(len(p),518):raise ValueError('Expected one Lab + OSNet row per detection')
    if not np.isfinite(gmc).all() or gmc.shape[1:]!=(2,3):raise ValueError('Invalid GMC')
    if p.empty or p.frame.min()<0 or p.frame.max()>=len(gmc):raise ValueError('Check zero-based frames and GMC length')
    nine=correct(p,candidates(p,feat,gmc),'motion')
    new,links=join(nine,edges(p,nine,feat,gmc),'global')
    q=p.assign(base_id=p.track_id,motion_id=nine,track_id=new)
    if q.duplicated(['frame','track_id']).any():raise ValueError('ID overlap')
    return q,links

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('tracks','features','gmc','output'):parser.add_argument(name,type=Path)
    args=parser.parse_args()
    q,links=apply(pd.read_csv(args.tracks),np.load(args.features),np.load(args.gmc))
    q.to_csv(args.output,index=False,mode='x')
    print(len(links),'links')
