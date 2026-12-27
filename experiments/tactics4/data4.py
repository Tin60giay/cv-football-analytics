from pathlib import Path
import sys, zipfile
import cv2 as cv
import numpy as np
root = Path(__file__).resolve().parents[2]
out = root/'outputs/tactics4'
out.mkdir(parents=True, exist_ok=True)
sn = root/'references/upstream/sn-gamestate'
sys.path.insert(0,str(sn/'plugins/calibration'))
clips = [151,157,163,170,136,139,145]
frames = [*range(0,750,5),749]
cv.setNumThreads(1)

class Source:
    def __init__(self):
        self.z = zipfile.ZipFile(root/'colab_upload/V8/soccer_v8.zip')
        self.idx = {Path(x).stem:x for x in self.z.namelist() if x.endswith('.jpg') and '/train/' not in x}

    def read(self,s,f):
        b = self.z.read(self.idx[f'SNMOT-{s}_{f:04d}'])
        im = cv.imdecode(np.frombuffer(b,np.uint8),cv.IMREAD_REDUCED_COLOR_2)
        assert im.shape == (540,960,3)
        return im
