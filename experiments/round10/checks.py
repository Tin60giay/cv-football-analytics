from apply10 import *
def demo():
    # Initial track A-B-A with impossible position jumps and two kits.
    t=np.arange(30)
    pos=np.where((t>=10)&(t<20),700,100)
    p=pd.DataFrame(dict(frame=t,x1=pos,x2=pos+30,y1=100,y2=190,track_id=1,track_id_raw=t//10+1))
    x=np.zeros((30,518))
    x[t,6+(pos==700).astype(int)]=1
    g=np.repeat(np.eye(2,3)[None],30,axis=0)
    q,links=apply(p,x,g)
    assert q.motion_id.nunique()==3 and len(links)==1
    assert q.track_id[0]==q.track_id[20]!=q.track_id[10]
    x[20:,6]=0
    x[20:,8]=1
    q,links=apply(p,x,g)
    assert q.track_id.nunique()==3
    q,links=apply(p[:10],x[:10],g)
    assert q.track_id.nunique()==1 and not len(links)
    print('Synthetic ABA, appearance veto and single segment OK')
if __name__=='__main__':
    demo()
    for s in sys.argv[1:]:
        out=Path('outputs/round9')
        q,_=apply(pd.read_csv(out/f'{s}_tracks.csv'),np.load(out/f'{s}_feature.npy'),np.load(out/f'gmc{s}.npy'))
        z=pd.read_csv(Path('outputs/round10')/f'{s}_tracks.csv')
        assert q.track_id.equals(z.track_id)
        print(s,'OK')
