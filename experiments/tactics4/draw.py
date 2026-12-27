from data4 import *
from geometry import project
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
import pandas as pd

bg=(30,21,13)
panel=(46,35,22)
fg=(249,246,231)
muted=(182,166,142)
mint=(174,235,100)
colors=[(248,205,57),(73,140,255),(185,181,167)]
aa=cv.LINE_AA

@lru_cache(4096)
def glyph(s,size,color):
    font=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',size)
    im=Image.new('L',(int(font.getlength(s))+4,size+10))
    ImageDraw.Draw(im).text((1,1),s,font=font,fill=255,anchor='lt')
    mask=np.array(im)
    return mask,color

def text(im,x,y,s,size=16,c=fg):
    mask,col=glyph(str(s),size,c)
    h,w=mask.shape
    dst=im[y:y+h,x:x+w]
    opacity=mask[:,:,None].astype('f')/255
    dst[:]=dst*(1-opacity)+opacity*col

def markings():
    def box(x,y,w,h):
        return [[x,y],[x+w,y],[x+w,y+h],[x,y+h],[x,y]]
    def arc(x,a,b):
        t=np.linspace(a,b,96)
        return np.c_[x+9.15*np.cos(t),34+9.15*np.sin(t)]
    lines=[box(0,0,105,68),[[52.5,0],[52.5,68]],arc(52.5,0,2*np.pi)]
    for x,sign in [(0,1),(105,-1)]:
        lines.extend([box(x,13.84,sign*16.5,40.32),box(x,24.84,sign*5.5,18.32)])
        angle=0 if sign==1 else np.pi
        lines.append(arc(x+sign*11,angle-.925,angle+.925))
    return [np.array(l) for l in lines]
lines=markings()

def pitch(im,scale,offset=(0,0)):
    for l in lines:
        cv.polylines(im,[np.int32(l*scale+offset)],False,(146,162,125),1,aa)
    for x in (11,52.5,94):
        cv.circle(im,tuple(np.int32(np.array([x,34])*scale+offset)),2,fg,-1,aa)

def heat(d):
    a=np.zeros((205,316),np.float32)
    for x,y in np.int32(d[['x_m','y_m']].values*3):
        a[y,x]+=1
    return cv.GaussianBlur(a,(49,49),8)

def heat_pair(d):
    d=d.dropna(subset=['x_m'])
    d=d[d.groupby(['frame','team']).track_id.transform('size')<=10]
    fields=[heat(d[d.team==i].dropna(subset=['x_m'])) for i in (0,1)]
    top=max(1e-6,np.max(fields))
    result=[]
    for i,h in enumerate(fields):
        palette=np.array([(43,56,22),colors[i],(188,247,255)])
        mat=np.stack([np.interp(np.sqrt(h/top),[0,.68,1],ch) for ch in palette.T],axis=2).astype('uint8')
        pitch(mat,3)
        result.append(mat)
    return result

def radar(im,rows):
    base=im[71:368,976:1426]
    base[:]=(48,67,26)
    pitch(base,4,(15,12))
    for i in [0,1,-1]:
        pts=np.array([[r.x_m,r.y_m] for r in rows if r.team==i and np.isfinite(r.x_m)])
        if not len(pts): continue
        pix=np.int32(pts*4+[15,12])
        if 4<=len(pts)<=10 and i>=0:
            hull=cv.convexHull(pix)
            layer=base.copy()
            cv.fillConvexPoly(layer,hull,colors[i],aa)
            cv.addWeighted(layer,.19,base,.81,0,base)
            cv.polylines(base,[hull],True,colors[i],2,aa)
            cv.drawMarker(base,tuple(np.int32(pix.mean(axis=0))),fg,cv.MARKER_CROSS,14,2,aa)
        for p in pix:
            cv.circle(base,tuple(p),7,bg,-1,aa)
            cv.circle(base,tuple(p),5,colors[i],-1,aa)

def overlay(pic,h,rows):
    if np.isfinite(h).all():
        inv=np.linalg.inv(h)
        layer=pic.copy()
        for l in lines:
            p=project(inv,l)
            cv.polylines(layer,[np.int32(p.clip(-10000,10000))],False,mint,2,aa)
        cv.addWeighted(layer,.52,pic,.48,0,pic)
    for r in rows:
        c=colors[r.team]
        cv.ellipse(pic,(int(r.u),int(r.v)),(11,4),0,0,360,bg,4,aa)
        cv.ellipse(pic,(int(r.u),int(r.v)),(11,4),0,0,360,c,2,aa)

def prepare(s,d,st):
    rows={f:list(g.itertuples()) for f,g in d.groupby('frame')}
    stats=list(st.itertuples())
    H=np.load(out/f'{s}_H.npy')
    base=np.full((864,1440,3),bg,np.uint8)
    text(base,20,17,'CV FOOTBALL',21,mint)
    text(base,207,19,f'SNMOT   /   {s}',18)
    text(base,976,18,'SƠ ĐỒ SÂN',20)
    text(base,1248,21,'105 × 68 m',16,muted)
    text(base,978,390,'NHÓM QUAN SÁT',17,muted)
    for i,title in enumerate(['Đội','Người','Rộng','Sâu','Diện tích']):
        text(base,[980,1054,1147,1240,1322][i],429,title,16,muted)
    for i,h in enumerate(heat_pair(d)):
        x=20+356*i
        text(base,x,618,'MẬT ĐỘ   /   ĐỘI '+ 'AB'[i],17,colors[i])
        base[650:855,x:x+316]=h
    text(base,742,618,'CÁCH ĐỌC',17,mint)
    for j,t in enumerate(['Đường xanh trên video là vạch sân chiếu ngược.',
                             'Dấu + là tâm nhóm. Đa giác nối các cầu thủ ngoài cùng.',
                             'Chấm xám là thủ môn hoặc cầu thủ chưa rõ đội.',
                             'Bản đồ nhiệt tổng hợp cả clip, dùng chung thang màu A và B.',
                             'Đo đội hình khi thấy 4–10 cầu thủ cùng đội, trừ thủ môn.']):
        text(base,742,656+39*j,t,17,fg if j<3 else muted)
    def render(source,f):
        im=base.copy()
        pic=source.read(s,f)
        people=rows.get(f,[])
        overlay(pic,H[f],people)
        im[56:596,:960]=pic
        radar(im,people)
        text(im,740,18,f'{f/25:05.2f} s   /   30 s',18)
        state=stats[2*f].status
        if state=='unknown':
            cv.rectangle(im,(1000,183),(1400,244),bg,-1)
            text(im,1060,201,'Chưa đủ mốc sân ổn định',21)
        text(im,1180,390,dict(anchor='Khung mốc',bridge='Nội suy ngắn',unknown='Tạm ẩn')[state],16,mint)
        for i in [0,1]:
            r=stats[2*f+i]
            vals=['AB'[i],str(r.n) if state!='unknown' else '–']
            vals += [f'{v:.1f} m' if np.isfinite(v) else '–' for v in [r.width_m,r.depth_m]]
            vals.append(f'{r.hull_m2:.0f} m²' if np.isfinite(r.hull_m2) else '–')
            for x,val in zip([980,1054,1147,1240,1322],vals):
                text(im,x,477+54*i,val,17,colors[i])
        return im
    return render

