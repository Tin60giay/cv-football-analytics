from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests,time
repo='martinjolif/football-player-detection'
root=Path('datasets/bench5/outside')
root.mkdir(exist_ok=True)
meta=requests.get('https://huggingface.co/api/datasets/'+repo).json()
def get(k):
    p=root/Path(k).name
    if p.exists():return
    for i in range(5):
        r=requests.get('https://huggingface.co/datasets/'+repo+'/resolve/main/'+k,timeout=60)
        if r.ok:
            p.write_bytes(r.content)
            return
        time.sleep(2)
    raise ValueError(k)
keys=[x['rfilename'] for x in meta['siblings'] if x['rfilename'].endswith(('.jpg','.txt')) and ('/images/' in x['rfilename'] or '/labels/' in x['rfilename'])]
with ThreadPoolExecutor(6) as pool:list(pool.map(get,keys))
print(len(keys))
