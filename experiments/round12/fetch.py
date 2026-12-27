from pathlib import Path
import requests,re,sys,time
from concurrent.futures import ThreadPoolExecutor
root=Path('datasets/round12')
url='https://huggingface.co/datasets/MCG-NJU/SportsMOT/resolve/main/'
size=6703191552
def block(a,b):
    for retry in range(4):
        try:
            r=requests.get(url+'dataset/train.tar',headers={'Range':f'bytes={a}-{b-1}'},timeout=60)
            if r.status_code==206 and len(r.content)==b-a and r.headers['Content-Range'].startswith(f'bytes {a}-'):return r.content
        except requests.RequestException:pass
        time.sleep(2)
    raise IOError((a,b))
def probe(a):
    buf=block(a,min(size,a+524288))
    m=re.search(rb'train/(v_[\w-]{11}_c\d+)/',buf)
    return str(a)+' '+(m[1].decode() if m else '?')
if __name__=='__main__' and 'index' in sys.argv:
    for split in ('football','train','val'):
        r=requests.get(url+'splits_txt/'+split+'.txt',timeout=30)
        r.raise_for_status()
        (root/(split+'.txt')).write_bytes(r.content)
    with ThreadPoolExecutor(6) as pool:
        lines=list(pool.map(probe,range(0,size,100*1024**2)))
    (root/'index.txt').write_text('\n'.join(lines))
    print('\n'.join(lines))
def download(s):
    import tarfile
    assert all(s in (root/(k+'.txt')).read_text().split() for k in ['train','football'])
    assert not any(i[:-5]==s[:-5] for i in (root/'val.txt').read_text().split())
    center=next(int(line.split()[0]) for line in (root/'index.txt').read_text().splitlines() if line.endswith(s))
    step=8*1024**2
    path=root/s
    (path/'img1').mkdir(exist_ok=True,parents=True)
    (path/'gt').mkdir(exist_ok=True)
    def read(a):
        p=path/f'{a}.bin'
        if not p.exists():p.write_bytes(block(a,min(size,a+step)))
        return p.read_bytes()
    prefix=('train/'+s+'/').encode()
    with ThreadPoolExecutor(5) as pool:
        offsets=[]
        for direction in [-1,1]:
            a=center-step if direction<0 else center
            while 0<=a<size:
                batch=[a+i*step*direction for i in range(4) if 0<=a+i*step*direction<size]
                bufs=list(pool.map(read,batch))
                offsets+=batch
                if prefix not in bufs[-1]:break
                a+=4*step*direction
    buf=b''.join(read(a) for a in sorted(offsets))
    for match in re.finditer(re.escape(prefix)+rb'(img1/\d{6}\.jpg|gt/gt\.txt|seqinfo\.ini)\x00',buf):
        pos=match.start()
        if pos%512:continue
        header=tarfile.TarInfo.frombuf(buf[pos:pos+512],'utf8','strict')
        data=buf[pos+512:pos+512+header.size]
        assert len(data)==header.size
        (path/match[1].decode()).write_bytes(data)
    print(s,len(list((path/'img1').glob('*.jpg'))),(path/'seqinfo.ini').read_text(),(path/'gt/gt.txt').stat().st_size,flush=True)
if __name__=='__main__' and 'index' not in sys.argv:
    for s in sys.argv[1:]:download(s)

