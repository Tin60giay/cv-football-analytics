from pathlib import Path
import sys,numpy as np,cv2
sys.path.insert(0,'src')
from cvfootball.data import SoccerData
from ultralytics.trackers.utils.gmc import GMC
cv2.setNumThreads(2)
d=SoccerData(Path('..'))
for n in [151,157,163,170,136,139,145]:
 s=f'SNMOT-{n}'
 f=Path('outputs/ablation7')/f'gmc{n}.npy'
 if f.exists():continue
 print(s,d.clips[s]['game'],d.clips[s]['info'],flush=True)
 g=GMC(method='sparseOptFlow')
 a=np.stack([g.apply(d.image(s,i)) for i in range(750)])
 assert np.isfinite(a).all()
 np.save(f,a)
