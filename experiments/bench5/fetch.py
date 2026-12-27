import requests,io,zipfile,time,sys
from pathlib import Path
base=Path('datasets/bench5')
class Remote(io.RawIOBase):
    def __init__(self,ds,size):
        self.ds,self.size,self.pos=ds,size,0
        self.url=f'https://huggingface.co/datasets/SoccerNet/{ds}/resolve/main/valid.zip?download=true'
        self.start=size-min(size,6000000)
        self.tail=self.fetch(self.start,size)
        self.cache=(0,b'')
    def fetch(self,a,b):
        path=base/f'{self.ds}-{a}-{b}.bin'
        if path.exists() and path.stat().st_size==b-a:return path.read_bytes()
        for i in range(5):
            try:
                r=requests.get(self.url,headers={'Range':f'bytes={a}-{b-1}'},timeout=60)
                assert r.status_code==206 and len(r.content)==b-a,(r.status_code,len(r.content))
                path.write_bytes(r.content)
                return r.content
            except Exception as e:print(e,flush=True);time.sleep(2)
        raise IOError((a,b))
    def seek(self,n,whence=0):
        self.pos=[0,self.pos,self.size][whence]+n
        return self.pos
    def tell(self):return self.pos
    def read(self,n=-1):
        a=self.pos;b=self.size if n<0 else min(self.size,a+n)
        self.pos=b
        if a>=self.start:return self.tail[a-self.start:b-self.start]
        x,buf=self.cache
        if not x<=a<=b<=x+len(buf):
            x=a;buf=self.fetch(a,min(self.size,max(b,a+16000000)))
            self.cache=(x,buf)
        return buf[a-x:b-x]
def openzip():
    return zipfile.ZipFile(Remote('SN-GSR-2024',11169497921))
if __name__=='__main__':
    z=openzip()
    print(len(z.filelist),[(a.filename,a.compress_size) for a in z.filelist[:8]])
    print([(a.filename,a.header_offset) for a in z.filelist if a.filename.endswith('.json')][:15])
    print([a.filename for a in z.filelist[750:758]])
