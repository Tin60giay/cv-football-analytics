from pathlib import Path
import nbformat,json,sys,hashlib
base=Path(__file__).resolve().parent
n=nbformat.read(base.parents[1]/'notebooks/16_V8_Colab_A100_L4.ipynb',as_version=4)
nbformat.validate(n)
for cell in n.cells:
    if cell.cell_type=='code':compile(cell.source,'nb','exec')
app=base/'qa'
cfg=json.loads((app/'config.json').read_text())
exec(next(c.source for c in n.cells if c.source.startswith('#@title 3')))
sys.path.insert(0,str(app))
from train import prepare
if not (app/'work/data/.ready').exists():prepare()
from evaluate import *
for tag in ('M','P2'):
    assert latest(OUT/tag)[0]==2
    for i in (0,1):
        ck=torch.load(OUT/tag/f'slot{i}/last.pt',map_location='cpu',weights_only=False)
        assert ck['epoch']==1-i and ck['optimizer'] and ck['ema']
    assert valid(OUT/tag,json.loads((OUT/tag/'done.json').read_text()))
assert json.loads((OUT/'M/slot1/state.json').read_text())['batch']==2
assert json.loads((OUT/'M/slot0/state.json').read_text())['batch']==1
for tag in ('V7','M','P2'):predict(tag)
# Exercise long tracks and the upstream split + merge paths with known continuous geometry.
rng=np.random.default_rng(42)
p=pd.DataFrame([dict(frame=f,track_id=f//110+1,conf=.9,x1=f,y1=10,x2=f+20,y2=50) for f in range(220)])
emb={(t,f):np.ones(512)+rng.normal(0,.01,512) for t,f in zip(p.track_id,p.frame)}
assert link(p,emb).track_id.nunique()==1
for f in (OUT/'videos').glob('*.mp4'):
    cap=cv2.VideoCapture(str(f))
    assert cap.read()[0] and cap.get(7)==24
    cap.release()
print('PASS notebook, snapshots, change batch, detection caches, long GTA merge, QA videos')
