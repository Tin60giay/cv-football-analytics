from audit import *
records=[]
for seq in clips:
    prev=None
    for f in range(750):
        raw=d.image_bytes(seq,f)
        img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_8)
        if prev is not None:
            records.append([seq,f,cv2.absdiff(img,prev).mean(),hashlib.sha256(raw).hexdigest()])
        prev=img
df=pd.DataFrame(records,columns=['seq','frame','mad','sha256'])
df.to_csv(out/'mad.csv',index=False)
print(df.groupby('seq').mad.describe(),df.sha256.duplicated().sum())
print(df[(df.seq=='SNMOT-157') & df.frame.between(417,425)].iloc[:,:3])
