import pandas as pd,cv2 as cv,numpy as np
from pathlib import Path
out=Path('outputs/round6')
d=pd.read_csv('outputs/bench5/RF_tracks.csv')
im=np.zeros((10*98,26*45,3),np.uint8)
ids=[]
for j,f in enumerate(range(37,750,75)):
    pic=cv.imread(f'datasets/bench5/RF/img1/{f+1:06}.jpg')
    for i,r in enumerate(d[d.frame==f].sort_values('x1').itertuples()):
        x,y=i*45,j*98
        crop=pic[max(0,int(r.y1)-2):int(r.y2)+2,max(0,int(r.x1)-2):int(r.x2)+2]
        im[y:y+76,x:x+44]=cv.resize(crop,(44,76))
        cv.putText(im,f'{j}.{i}',(x+1,y+91),0,.43,(255,255,255),1,cv.LINE_AA)
        ids.append([f'{j}.{i}',f,r.track_id,r.cls])
cv.imwrite(str(out/'rf_crops.jpg'),im)
# Visual review of these exact crops only. Not ground truth or a detection recall test.
ref='0.13 0.23 1.14 1.23 2.15 3.12 4.9 5.11 5.23 6.10 7.11 8.11 9.11'.split()
gk='0.1 1.1 2.0 5.21 6.21 7.20 8.20 9.0 9.22'.split()
uncertain='0.10 1.7 1.10 2.4 3.6 4.5 5.4 6.3 7.3 8.4 9.6 9.7'.split()
a=pd.DataFrame(ids,columns=['crop','frame','track','prediction'])
a['visual_review']=['unclear' if k in uncertain else 'referee' if k in ref else 'goalkeeper' if k in gk else 'player' for k in a.crop]
print(pd.crosstab(a.visual_review,a.prediction))
a.to_csv(out/'rf_sample.csv',index=False)
