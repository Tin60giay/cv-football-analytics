exec(open('outputs/possession3/sample.py').read().split('for s in')[0])
rows=[]
for s in [151,157,163,170,136,139,145]:
 d=pd.read_csv(p.parent/f'ablation7/chosen_tracks/SNMOT-{s}_v8.csv.gz')
 for i,g in d[d.cls=='goalkeeper'].groupby('track_id'):
  if len(g)<20:continue
  ims=[]
  for r in g.iloc[np.linspace(0,len(g)-1,5).astype(int)].itertuples():
   k=('val' if s>=151 else 'test')+f'/SNMOT-{s}_{r.frame:04d}.jpg'
   im=cv.imdecode(np.frombuffer(z.read('main/images/'+k if 'main/images/'+k in z.namelist() else 'extra/'+Path(k).name),np.uint8),1)
   ims.append(cv.resize(im[max(0,int(r.y1)):int(r.y2),max(0,int(r.x1)):int(r.x2)],(55,85)))
  a=np.hstack([np.zeros((85,105,3),np.uint8)]+ims);cv.putText(a,f'{s} #{i}',(0,50),0,.52,(255,255,255),1);rows.append(a)
cv.imwrite(str(p/'key.jpg'),np.vstack(rows))
