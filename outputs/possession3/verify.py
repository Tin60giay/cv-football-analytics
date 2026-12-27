from study import *
import cv2
a=pd.read_csv(p/'audit.csv')
tab=pd.read_csv(p/'clips.csv')
assert len(tab)==896 and tab.groupby('clip')['mask'].nunique().eq(128).all()
assert len(a)==290
for s in clips:
 d=pd.read_csv(p/f'{s}.csv');t=tracks(s)
 assert np.array_equal(d.frame,np.arange(N))
 for r in d.dropna(subset=['holder']).itertuples():
  assert any(q.track_id==r.holder and (kits[s].get(q.track_id,q.team) if q.cls=='goalkeeper' else q.team)==r.team for q in t[r.frame])
 assert (d.t0==(d.team==0).cumsum()).all() and (d.t1==(d.team==1).cumsum()).all()
 print(s, d.state.value_counts().to_dict())
for game in [9,8]:
 sub=a[(a['clip']>=151)==(game==9)]
 for version,m in [('V1',0),('V2',126)]:
  row=pd.read_csv(p/f'game{game}.csv').set_index('mask').loc[m]
  for k,v in metrics(sub.ref.values,sub[version].values).items():assert np.isclose(row[k],v)
 print(pd.crosstab(sub.ref,sub.V2))
if '--video' in sys.argv:
 cap=cv2.VideoCapture(str(p/'Compare_V1_V2.mp4'))
 assert cap.get(5)==25 and cap.get(7)==5250
 n=0
 while cap.grab():
  if n%750==0 or n==5249:
   ok,img=cap.retrieve();assert ok and img.shape==(720,1920,3)
   if n==0:cv2.imwrite(str(p/'first.jpg'),cv2.resize(img,(960,360)))
  n+=1
 assert n==5250
 print('Verified',n)
