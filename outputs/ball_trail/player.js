const el=id=>document.getElementById(id), video=el('v'), ctx=el('overlay').getContext('2d')
const buttons=clips.map(({clip,start},i)=>{
  let b=document.createElement('button')
  b.textContent=clip
  b.onclick=()=>{video.currentTime=(i*750+start)/25;video.play()}
  el('list').append(b)
  return b
})
el('back').onclick=()=>video.currentTime=Math.max(0,video.currentTime-3)
el('rate').onchange=e=>video.playbackRate=Number(e.target.value)
for(const o of el('rate').options){o.value=o.text;o.text+='×'}
function draw(t){
  if(video.readyState<2)return
  const f=Math.min(5249,Math.floor(t*25+.0001)), j=Math.floor(f/750)
  buttons.forEach((b,i)=>b.classList.toggle('active',i===j))
  const [path,multi]=clips[j].frames[f%750], pts=path.slice(-Number(el('size').value))
  ctx.clearRect(0,0,1280,720)
  const pink='#ff80de',orange='#ff9947',gold='#ffe540'
  const [x,y,k]=pts.at(-1)||[],color=!pts.length?'#bbcad1':k?pink:multi?orange:gold
  el('state').style.color=color
  el('state').textContent=!el('on').checked?'Video gốc':!pts.length?'Mất dấu':multi?'Nhiều ứng viên':k?'Nội suy':'Đang bám bóng'
  if(!pts.length||!el('on').checked)return
  ctx.save()
  ctx.shadowColor='#051016';ctx.shadowBlur=4
  ctx.lineCap='round'
  ctx.save()
  ctx.beginPath();ctx.rect(0,0,1280,720);ctx.moveTo(x+11,y);ctx.arc(x,y,11,0,2*Math.PI);ctx.clip('evenodd')
  for(let i=1;i<pts.length;i++){
    const [a,b,c]=pts[i-1],[u,v,d]=pts[i],q=i/pts.length
    ctx.strokeStyle=c||d?pink:multi?orange:'rgb('+Math.round(32+223*q)+',230,'+Math.round(255-191*q)+')'
    ctx.lineWidth=2+3*q;ctx.globalAlpha=.45+.55*q
    ctx.setLineDash(c||d?[2,8]:[])
    ctx.beginPath();ctx.moveTo(a,b);ctx.lineTo(u,v);ctx.stroke()
  }
  ctx.restore()
  function ring(X,Y,r){
    ctx.setLineDash(k?[6,6]:[])
    ctx.beginPath();ctx.arc(X,Y,r,0,Math.PI*2)
    ctx.lineWidth=5;ctx.strokeStyle='#101924';ctx.stroke()
    ctx.lineWidth=3;ctx.strokeStyle=color;ctx.stroke()
  }
  ring(x,y,15)
  if(el('zoom').checked){
    const a=Math.max(0,Math.min(x-56,1168)),b=Math.max(0,Math.min(y-32,656)),l=x>832?24:1032
    ctx.fillStyle='#101924';ctx.fillRect(l-3,475,230,134)
    ctx.drawImage(video,a,b,112,64,l,478,224,128)
    ring(l+2*(x-a),478+2*(y-b),20)
  }
  ctx.restore()
}
const redraw=()=>draw(video.currentTime)
for(const e of ['loadeddata','seeked','pause'])video.addEventListener(e,redraw)
for(const id of ['on','size','zoom'])el(id).onchange=redraw
function next(_,m){draw(m.mediaTime);video.requestVideoFrameCallback(next)}
if(video.requestVideoFrameCallback)video.requestVideoFrameCallback(next)
else requestAnimationFrame(function tick(){redraw();requestAnimationFrame(tick)})
redraw()
