from evaluate9 import *
import zipfile,zlib,cv2 as cv
def overlap():
    with zipfile.ZipFile('colab_upload/V8/soccer_v8.zip') as z:
        train={x.CRC for x in z.infolist() if '/images/train/' in x.filename and x.filename.endswith('.jpg')}
    assert train
    rows=[]
    for s in fresh:
        assert not any(k[:-5]==s[:-5] for k in (data/'train.txt').read_text().split())
        files=list((data/s/'img1').glob('*.jpg'))
        dup=sum(zlib.crc32(f.read_bytes()) in train for f in files)
        rows.append([s,len(files),len(train),dup])
    pd.DataFrame(rows,columns=['clip','frames','train_crc','overlap']).to_csv(out/'overlap.csv',index=False)
    print(rows)
    gallery=[]
    for n in [60,97,116,187,132,151]:
        im=archive.image(f'SNMOT-{n:03}',100)
        gallery.append(cv.resize(im,(384,216)))
    cv.imwrite(str(out/'local.jpg'),np.vstack([np.hstack(gallery[i:i+2]) for i in range(0,6,2)]))
def verify():
    rows=[]
    for s in seen+fresh:
        p=pd.read_csv(out/f'{s}_tracks.csv') if s in fresh else load(s)
        q=pd.read_csv(out/f'{s}_corrected.csv')
        assert np.array_equal(q.before_id,p.track_id)
        pd.testing.assert_frame_equal(q[p.columns].drop(columns='track_id'),p.drop(columns='track_id'),check_dtype=False)
        assert not q.duplicated(['track_id','frame']).any()
        t=pd.read_csv(out/f'{s}_links.csv')
        a=t[t.cut]
        assert q.track_id.nunique()-p.track_id.nunique()==len(a)
        for k,b in a.groupby(a.raw1==a.raw2):
            x=b.dropna(subset=['gt_before','gt_after'])
            rows.append([s,'within_raw' if k else 'between_raw',len(b),len(x),sum(x.gt_before!=x.gt_after),sum(x.gt_before==x.gt_after)])
    d=pd.DataFrame(rows,columns='clip type cuts known different same'.split())
    print(d.groupby([d['clip'].isin(fresh),'type']).sum(numeric_only=True))
    d.to_csv(out/'cuts.csv',index=False)
if __name__=='__main__':
    if 'overlap' in sys.argv:overlap()
    else:verify()
