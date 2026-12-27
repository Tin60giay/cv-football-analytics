import sys,time,os
sys.path.insert(0,'experiments/bench5')
from predict import *
import people
from full_people import d
dst=Path('outputs/round6')
extra=['SNGS-051','SNGS-032']
new=['RF','M116']+extra
if __name__=='__main__':
    cap=cv.VideoCapture('reproductions/roboflow_soccer/upstream/examples/soccer/data/2e57b9_0.mp4')
    for s in new[:2]:
        (base/s/'img1').mkdir(exist_ok=True,parents=True)
        for f in range(750):
            p=base/s/'img1'/f'{f+1:06d}.jpg'
            if s=='RF':
                ok,im=cap.read()
                assert ok
                if not p.exists():cv.imwrite(str(p),im,[cv.IMWRITE_JPEG_QUALITY,97])
            elif not p.exists():p.write_bytes(d.image_bytes('SNMOT-116',f))
    people.clips=new
    for s in new:
        while len(list((base/s/'img1').glob('*.jpg')))<750:time.sleep(3)
        people.clips=[s]
        people.main()
