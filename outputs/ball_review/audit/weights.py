import requests,zipfile,hashlib,pickletools,io,concurrent.futures
def check(k):
    url=f'https://github.com/mguti97/SoccerNet-v3D/releases/download/v1.0.0/yolo-{k}.pt'
    r=requests.get(url,timeout=60)
    r.raise_for_status()
    z=zipfile.ZipFile(io.BytesIO(r.content))
    p=z.read(next(i for i in z.namelist() if i.endswith('data.pkl')))
    ops=[v for o,v,i in pickletools.genops(p) if v is not None]
    print(k,len(r.content),hashlib.sha256(r.content).hexdigest(),[ops[i:i+4] for i,v in enumerate(ops) if v in ('imgsz','names','model','version','data','train_args','epochs')][-10:],flush=True)
with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(check,['sn-ball-opt','sn-ball','issia-ball-opt']))
