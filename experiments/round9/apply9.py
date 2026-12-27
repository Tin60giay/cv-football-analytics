"""Apply the locked motion rule to one C+V CSV and its sparseOptFlow transforms."""
from guard import candidates,correct,np,pd
import argparse
from pathlib import Path

def apply(p,gmc):
    # Motion ignores appearance. A shared zero row avoids loading embeddings.
    c=candidates(p,np.broadcast_to(np.zeros(518),(len(p),518)),gmc)
    return p.assign(before_id=p.track_id,track_id=correct(p,c,'motion'))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ['tracks','gmc','output']:parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    if args.output.exists():parser.error('Choose a new output path')
    result=apply(pd.read_csv(args.tracks),np.load(args.gmc))
    result.to_csv(args.output,index=False,mode='x')
