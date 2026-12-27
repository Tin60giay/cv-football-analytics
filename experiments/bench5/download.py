from fetch import *
from concurrent.futures import ThreadPoolExecutor
import json
z=openzip()
labels=[a for a in z.filelist if a.filename.endswith('.json')][:3]
def clip(label):
    name=label.filename.split('/')[0]
    local=openzip()
    folder=base/name
    (folder/'img1').mkdir(exist_ok=True,parents=True)
    for e in local.filelist:
        if e.filename.startswith(name+'/') and not e.is_dir():
            p=base/e.filename
            if not p.exists():p.write_bytes(local.read(e))
    print(name,'ready',flush=True)
def cal():
    d=Remote('SN-Calibration-2023',501188633)
    with (base/'cal.zip').open('wb') as f:
        for i in range(0,d.size,20000000):f.write(d.fetch(i,min(i+20000000,d.size)))
    print('cal ready',flush=True)
with ThreadPoolExecutor(4) as pool:
    jobs=[pool.submit(clip,a) for a in labels]+[pool.submit(cal)]
    for j in jobs:j.result()
