from possession import *
records=[]
runs=[]
for s in clips:
    layers=[]
    for version,folder in [('V2',Path('outputs/possession3')),('V3',dest)]:
        d=pd.read_csv(folder/f'{s}.csv')
        a=np.where(d.team==0,'A',np.where(d.team==1,'B',np.where(d.state=='duel','C',
             np.where(d.state.isin(['restart','boundary']),'D',np.where(d.state=='multiple','M','U')))))
        layers.append(''.join(a))
        for i,j in core.runs(a):
            runs.append([s,version,i,j-1,i/25,j/25,a[i],(j-i)/25])
    records.append(dict(clip=s,layers=layers))
pd.DataFrame(runs,columns='clip version first last start_s end_s category seconds'.split()).to_csv(dest/'timeline.csv',index=False)
html="""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kiểm soát bóng · V3</title>
<style>
*{box-sizing:border-box}body{background:#0d1825;color:#ebf4fc;max-width:1180px;margin:auto;padding:24px;font:16px/1.5 system-ui}h1{font-size:clamp(22px,3vw,32px);margin:4px 0}small,a{color:#75e6ba}video{width:100%;background:#10161f;border-radius:8px;display:block;margin-top:16px}button{font:inherit;color:inherit;background:#1c3146;border:1px solid #345069;border-radius:6px;padding:6px 12px;cursor:pointer}button:hover,button.on{border-color:#80efca;color:#80efca}.flex{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:12px 0}span{margin-right:10px}i{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:5px}p{color:#b4c5d7;margin:8px 0}canvas{width:100%;height:30px;cursor:pointer;border-radius:4px}.row{display:grid;grid-template-columns:36px auto;align-items:center;margin:6px 0}#info{font-variant-numeric:tabular-nums;color:#ebf4fc}footer{border-top:1px solid #33485c;margin-top:20px;padding:12px 0;font-size:14px}#legend{font-size:14px}
</style>
<small>CV FOOTBALL &nbsp; / &nbsp; 07 CLIP &nbsp; / &nbsp; 25 FPS</small>
<h1>Kiểm soát bóng · V2 và V3</h1>
<p>Chọn clip hoặc bấm trên dòng thời gian để xem pha bóng. Mỗi clip dài 30 giây.</p>
<nav class="flex" id="nav"></nav>
<video id="video" preload="metadata" controls playsinline src="Compare_V2_V3.mp4"></video>
<div class="flex" id="legend"></div>
<div class="row">V2<canvas width="1500" height="48"></canvas></div><div class="row">V3<canvas width="1500" height="48"></canvas></div>
<p id="info"></p><div class="flex" id="jumps"></div>
<footer><p>Độ phủ là thời gian gán được A hoặc B chia cho 30 giây. Màu đội chỉ có nghĩa trong từng clip. Cảnh báo là dự đoán, kể cả khi bóng vẫn đang lăn.</p>
<a href="report.md">Báo cáo</a> · <a href="scores.csv">Điểm số</a> · <a href="timeline.csv">Các đoạn theo trạng thái</a> · <a href="audit.csv">Mốc đối chiếu</a></footer>
<script>
const data=DATA, el=id=>document.getElementById(id),vid=el('video'),bars=[...document.querySelectorAll('canvas')];
const colors={A:'#36c4ff',B:'#ff8845',C:'#ffe069',D:'#d679bd',M:'#ae9aff',U:'#46596e'}, names={A:'Đội A',B:'Đội B',C:'Tranh chấp',D:'Nghi bóng chết',M:'Nhiều ứng viên',U:'Chưa rõ'};
let cur=0;
function jump(i,t){vid.currentTime=i*30+t+.001;draw()}
function add(box,label,fn){let b=document.createElement('button');b.textContent=label;b.onclick=fn;el(box).appendChild(b);return b}
const nav=data.map((d,i)=>add('nav',d.clip,()=>jump(i,0)));
for(let k in colors){let z=document.createElement('span');z.innerHTML='<i style="background:'+colors[k]+'"></i>'+names[k];el('legend').appendChild(z)}
for(let [i,t,n] of [[0,3.6,'Chờ giao bóng'],[3,27,'Góc sân'],[4,20,'Nhiều bóng'],[5,27,'Gán sai khi dừng'],[6,20,'Thủ môn #192']])add('jumps',n,()=>jump(i,t));
bars.forEach(c=>c.onclick=e=>jump(cur,Math.min(29.96,30*e.offsetX/c.clientWidth)));
function draw(){
cur=Math.min(6,Math.floor(vid.currentTime/30));let f=Math.min(749,Math.floor(vid.currentTime*25+.0001)-750*cur);
nav.forEach((b,i)=>b.classList.toggle('on',i===cur));
let d=data[cur],labels=[];
d.layers.forEach((a,j)=>{let ctx=bars[j].getContext('2d');for(let i=0;i<750;i++){ctx.fillStyle=colors[a[i]];ctx.fillRect(2*i,0,2,48)}ctx.fillStyle='#fff';ctx.fillRect(2*f,0,4,48);labels.push('V'+(j+2)+' '+names[a[f]]+' · phủ '+((a.match(/[AB]/g)||[]).length/7.5).toFixed(1)+'%')});
el('info').textContent='Clip '+d.clip+'  /  '+(f/25).toFixed(2)+' s  /  '+labels.join('  /  ');
}
vid.ontimeupdate=draw;vid.onseeked=draw;draw()
</script></html>"""
(dest/'index.html').write_text(html.replace('=DATA,','='+json.dumps(records)+','),encoding='utf-8')
