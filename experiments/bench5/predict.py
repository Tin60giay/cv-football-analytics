from pathlib import Path
import os,sys,time,zipfile,json
os.environ.update(YOLO_OFFLINE='true',OMP_NUM_THREADS='2')
sys.path[:0]=['experiments/tactics4','experiments/ablation7','outputs/three_models','src']
from data4 import cv,np,frames
import infer,geometry
base=Path('datasets/bench5')
out=Path('outputs/bench5')
out.mkdir(exist_ok=True)
clips=['SNGS-033','SNGS-052','SNGS-091']
def read(s,f,flag=1):
    return cv.imread(str(base/s/'img1'/f'{f+1:06}.jpg'),flag)
class GSR:
    def read(self,s,f):return read(s,f,cv.IMREAD_REDUCED_COLOR_2)
class Cal:
    def __init__(self):
        self.z=zipfile.ZipFile(base/'cal.zip')
        names=sorted(k for k in self.z.namelist() if k.endswith('.jpg') and k[:-4]+'.json' in self.z.namelist())
        assert len(names)>=100
        self.names=[names[i] for i in np.linspace(0,len(names)-1,100,dtype=int)]
        (out/'cal_names.json').write_text(json.dumps(self.names))
    def read(self,s,f):
        return cv.resize(cv.imdecode(np.frombuffer(self.z.read(self.names[f]),np.uint8),1),(960,540))
if __name__=='__main__':
    for s in clips:
        while len(list((base/s/'img1').glob('*.jpg')))<750:time.sleep(3)
        for w in ['SV_kp','SV_lines']:
            infer.run(w,GSR(),[s],frames,out)
    if (base/'cal.zip').stat().st_size==501188633:
        for w in ['SV_kp','SV_lines']:infer.run(w,Cal(),['cal'],range(100),out)
