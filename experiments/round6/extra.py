import sys
sys.path.insert(0,'experiments/bench5')
from fetch import *
from concurrent.futures import ThreadPoolExecutor
def fetch(s):
    z=openzip()
    for e in z.filelist:
        if e.filename.startswith(s+'/') and not e.is_dir():
            p=base/e.filename
            p.parent.mkdir(parents=True,exist_ok=True)
            if not p.exists():p.write_bytes(z.read(e))
    assert len(list((base/s/'img1').glob('*.jpg')))==750
    print(s,'ready')
with ThreadPoolExecutor(2) as pool:list(pool.map(fetch,['SNGS-051','SNGS-032']))
