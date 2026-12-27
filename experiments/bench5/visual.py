from metrics import *
from draw import pitch,text,lines,bg,fg,muted,mint
def heatmap():
    a=pd.read_csv(out/'heat.csv')
    canvas=np.full((1530,1140,3),bg,np.uint8)
    text(canvas,34,23,'CV FOOTBALL    /    SOCCERNET GSR',20,mint)
    text(canvas,34,65,'Mật độ cầu thủ trong vùng quan sát',32)
    for x,t in zip([32,408,778],['Nhãn GSR','V8 C+V và NBJW','Độ lệch tuyệt đối']):
        text(canvas,x,128,t,19,muted)
    for i,r in enumerate(a[a['mode']=='demo'].itertuples()):
        f=np.load(out/f'{r.clip}_heat.npz')
        A=f[f'g{r.team}'];B=f[f'p{r.team}']
        peak=max(A.max(),B.max())
        y=165+i*220
        for x,h in zip([32,408,778],[A,B,np.abs(A-B)]):
            palette=np.array([(48,50,20),(139,190,16),(133,232,255)])
            im=np.stack([np.interp(np.sqrt(h/peak),[0,.6,1],ch) for ch in palette.T],axis=2).astype('uint8')
            pitch(im,3)
            canvas[y:y+181,x:x+280]=cv.resize(im,(280,181),interpolation=cv.INTER_AREA)
        text(canvas,32,y+186,r.clip+'   /   '+['Left','Right'][r.team],16)
        text(canvas,408,y+186,f'Chồng lấp   {100*r.overlap:.1f}%',16,mint)
        text(canvas,778,y+186,f'{r.pred:,} / {r.gt:,} vị trí',16,muted)
    text(canvas,32,1490,'Mỗi hàng dùng chung thang màu. Hai phân bố được chuẩn hóa trước khi so sánh.',16,muted)
    cv.imwrite(str(out/'heat.png'),canvas)
def examples():
    s=clips[-1]
    a=json.loads((base/s/'Labels-GameState.json').read_bytes())
    gt={int(b['image_id'][-6:])-1:b['lines'] for b in a['annotations'] if b['supercategory']=='pitch'}
    H=np.load(out/f'{s}_H.npy')
    im=np.full((710,1100,3),bg,np.uint8)
    text(im,24,16,'SNGS-091     /     Nhãn vạch sân GSR',20,(45,190,255))
    text(im,576,16,'Vạch chiếu từ minimap',20,mint)
    for i,f in enumerate([107,550]):
        pic=GSR().read(s,f)
        left=pic.copy();right=pic.copy()
        for name,pts in gt[f].items():
            if name.startswith('Goal'):continue
            cv.polylines(left,[np.int32([[p['x']*960,p['y']*540] for p in pts])],False,(45,190,255),3,cv.LINE_AA)
        for l in lines:
            cv.polylines(right,[np.int32(geometry.project(np.linalg.inv(H[f]),l).clip(-10000,10000))],False,mint,3,cv.LINE_AA)
        y=58+325*i
        for x,p in [(14,left),(554,right)]:im[y:y+297,x:x+528]=cv.resize(p,(528,297))
        text(im,22,y+300,f'{f/25:.2f} s     /     Khung {f}',15)
    cv.imwrite(str(out/'review.jpg'),im)
if __name__=='__main__':
    examples()
    if (out/'heat.csv').exists():heatmap()
