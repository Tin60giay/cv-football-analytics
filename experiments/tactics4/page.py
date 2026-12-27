from draw import *
import json

d=pd.read_csv(out/'players.csv').dropna(subset=['x_m'])
a=pd.read_csv(out/'shape.csv')
summary=pd.read_csv(out/'summary.csv')
data={}
for s in clips:
    df=d[d['clip']==s]
    ids={}
    for track,g in df.groupby('track_id'):
        if len(g)<10: continue
        ids[str(track)]=g[['frame','x_m','y_m','team']].round(2).values.tolist()
    v=a[a['clip']==s]
    shape=[v[v.team==t][['width_m','depth_m','hull_m2','cx_m','cy_m']].round(1).values.tolist() for t in (0,1)]
    data[s]=dict(ids=ids,shape=shape,summary=summary[summary['clip']==s].iloc[0].to_dict())
html="""<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CV Football · Phân tích đội hình</title>
<style>
*{box-sizing:border-box}body{background:#0d151e;color:#eef7f8;font:16px/1.5 Segoe UI,Arial;margin:0 auto;padding:3vw;max-width:1350px}
header,nav,.row{display:flex;flex-wrap:wrap;align-items:center;gap:12px}header{justify-content:space-between}
h1{font-size:clamp(24px,4vw,42px);margin:0}small,a{color:#76e5bb}small{font-weight:700;letter-spacing:2px}a{margin-right:14px}
button,select{border:1px solid #3c505e;background:#172531;color:white;font:inherit;border-radius:8px;padding:7px 16px;cursor:pointer}
.active{background:#78ebbd;color:#122726}nav{margin:22px 0}p{color:#b2c5d2;margin:10px 0 20px}
video,canvas{width:100%;border-radius:10px;display:block}section{background:#152431;padding:22px;border-radius:14px;flex:1;min-width:min(100%,400px)}
h2{font-size:20px;margin:0 0 12px}.row{align-items:stretch;margin:22px 0}#info{color:#8edfc7}
</style>
<header><div><small>CV FOOTBALL &nbsp; / &nbsp; V8 C+V</small><h1>Phân tích đội hình</h1></div>
<div><a href="players.csv">Tọa độ CSV</a><a href="shape.csv">Đội hình CSV</a><a href="report.md">Báo cáo</a></div></header>
<nav id="tabs"></nav><p id="info"></p>
<video controls playsinline preload="metadata" id="film"></video>
<div class="row"><section><h2>Quỹ đạo theo ID</h2><select id="who"></select>
<p id="duration"></p><canvas id="path" width="630" height="408"></canvas>
<p>Chấm trắng đánh dấu vị trí tại thời điểm đang xem. ID có thể bị đổi hoặc nối nhầm. Chỉ liệt kê ID có ít nhất 10 khung định vị.</p></section>
<section><h2>Biến động theo thời gian</h2>
<select id="metric"><option>Chiều rộng (m)</option><option>Chiều sâu (m)</option><option>Diện tích bao lồi (m²)</option><option>Khoảng cách hai tâm (m)</option></select>
<p><b style="color:#39cdf8">Đội A</b> • <b style="color:#ff8c49">Đội B</b> &nbsp; / &nbsp; Bấm biểu đồ để tua video</p>
<canvas id="graph" width="630" height="408"></canvas>
<p>Khoảng trống là lúc thiếu dữ liệu. Chỉ tính cho nhóm 4–10 cầu thủ mỗi đội trong ảnh. Đường xanh lá biểu thị khoảng cách giữa hai tâm.</p></section></div>
<p>Hai bản đồ nhiệt trong video cộng dồn theo clip. Mật độ cao có thể do camera quan sát khu vực đó lâu hơn. A/B chỉ có ý nghĩa trong từng clip. Tọa độ ước lượng theo sân chuẩn 105 × 68 m.</p>
<script>
const data=DATA, lines=LINES, colors=['#39cdf8','#ff8c49','#9fb6bd'];
let current;
const $=id=>document.getElementById(id), film=$('film'), who=$('who'), metric=$('metric');
function loadClip(s){
 current=data[s];film.poster=s+'.jpg';film.src=s+'.mp4';
 for(const b of $('tabs').children)b.className=b.textContent==s?'active':'';
 let z=current.summary;
 $('info').textContent='SNMOT '+s+'    •    Có sơ đồ '+(z.available/25).toFixed(2)+' / 30 s    •    Đo được cả hai nhóm '+(z.both/25).toFixed(2)+' s';
 who.replaceChildren();
 for(const [id,p] of Object.entries(current.ids).sort((a,b)=>b[1].length-a[1].length)){
 who.add(new Option('ID '+id+' · '+(['Đội A','Đội B'][p[0][3]]||'Chưa gán đội'),id))}
 draw()
}
function draw(){
 const f=Math.min(749,Math.floor(film.currentTime*25)),p=current.ids[who.value];
 let c=$('path').getContext('2d');c.fillStyle='#183f35';c.fillRect(0,0,630,408);
 c.lineWidth=2;c.strokeStyle='#87aa99';
 for(const line of lines){c.beginPath();for(let [x,y] of line)c.lineTo(x*6,y*6);c.stroke()}
 $('duration').textContent=(p.length/25).toFixed(2)+' giây có tọa độ trong clip';
 for(let [i,[t,x,y,k]] of p.entries()){
 c.fillStyle=c.strokeStyle=colors[k]||colors[2];
 if(i&&t-p[i-1][0]==1){c.beginPath();c.moveTo(p[i-1][1]*6,p[i-1][2]*6);c.lineTo(x*6,y*6);c.stroke()}
 c.fillRect(x*6-1,y*6-1,3,3)}
 let here=p.find(a=>a[0]==f);if(here){c.beginPath();c.arc(here[1]*6,here[2]*6,7,0,7);c.fillStyle='white';c.fill()}
 c=$('graph').getContext('2d');c.clearRect(0,0,630,408);c.font='17px Arial';
 let m=metric.selectedIndex,[a,b]=current.shape;
 let series=m<3?[a,b].map(g=>g.map(r=>r[m])):[a.map((r,i)=>r[3]==null||b[i][3]==null?null:Math.hypot(r[3]-b[i][3],r[4]-b[i][4]))];
 let max=Math.max(4,Math.ceil(Math.max(...series.flat())/4)*4);
 for(let i=0;i<=4;i++){c.fillStyle='#b6c9cd';c.fillText(max*i/4,0,365-85*i);c.fillStyle='#36505a';c.fillRect(55,360-85*i,555,1)}
 for(let i=0;i<=30;i+=5){c.fillStyle='#b6c9cd';c.fillText(i+'s',48+18.5*i,394)}
 series.forEach((v,i)=>{c.beginPath();c.strokeStyle=m==3?'#76e5bb':colors[i];c.lineWidth=2;
 v.forEach((n,j)=>{if(n!=null)c[v[j-1]==null?'moveTo':'lineTo'](55+j*.74,360-n*340/max)});c.stroke()});
 c.fillStyle='white';c.fillRect(55+f*.74,20,2,340)
}
$('graph').onclick=e=>{film.currentTime=Math.min(29.96,Math.max(0,(e.offsetX*630/e.target.clientWidth-55)/18.5))};
for(let s of [151,157,163,170,136,139,145]){let b=document.createElement('button');b.textContent=s;b.onclick=()=>loadClip(s);$('tabs').append(b)}
who.onchange=metric.onchange=film.ontimeupdate=draw;loadClip(157)
</script></html>"""
(out/'index.html').write_text(html.replace('DATA',json.dumps(data,separators=(',',':')).replace('NaN','null')).replace('LINES',json.dumps([l.tolist() for l in lines])),encoding='utf8')
