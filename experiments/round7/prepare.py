import sys
sys.path.insert(0,'experiments/bench5')
from predict import *
import people
from full_people import d
from fetch import openzip
from concurrent.futures import ThreadPoolExecutor
new=['M067','M103','SNGS-053']
def unpack(s):
    folder=base/s/'img1'
    folder.mkdir(exist_ok=True,parents=True)
    if s.startswith('M'):
        for f in range(750):
            p=folder/f'{f+1:06}.jpg'
            if not p.exists():p.write_bytes(d.image_bytes('SNMOT-'+s[1:],f))
    else:
        z=openzip()
        for e in z.filelist:
            if e.filename.startswith(s+'/') and not e.is_dir():
                p=base/e.filename
                if not p.exists():p.write_bytes(z.read(e))
    assert len(list(folder.glob('*.jpg')))==750
    print(s,'ready')
    people.gmc(s)
    print(s,'gmc')
if __name__=='__main__':
    if 'pitch' in sys.argv:
        for s in ['M116',*new]:
            while not (out/f'gmc{s}.npy').exists():time.sleep(3)
            for w in ['SV_kp','SV_lines']:infer.run(w,GSR(),[s],frames,out)
            geometry.calibrate(s,out,out)
            print(s,'H')
    else:
        with ThreadPoolExecutor(3) as pool:
            jobs=[pool.submit(unpack,s) for s in new]
            for s,j in zip(new,jobs):
                j.result()
                people.clips=[s]
                people.main()
