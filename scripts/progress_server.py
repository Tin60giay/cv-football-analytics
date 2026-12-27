"""Local read-only training monitor. Bind only to 127.0.0.1; exit after 12 hours."""
import argparse
import csv
import ctypes
import io
import json
import re
import subprocess
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HTML = r'''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CV Football · Tiến độ train</title><style>
*{box-sizing:border-box}body{margin:0;background:#f5f6fa;color:#172134;font:15px system-ui,sans-serif}.wrap{max-width:1180px;margin:auto;padding:30px}.head{display:flex;align-items:center;justify-content:space-between;gap:20px}h1{font-size:28px;margin:5px 0 8px}.sub{color:#647086}.pill{padding:9px 15px;background:#e7efff;border-radius:30px;color:#2459bd;font-weight:650}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:24px 0}.card,.panel{background:white;border:1px solid #e3e7f0;border-radius:15px;padding:20px}.label{color:#647086;font-size:13px}.value{font-size:27px;font-weight:700;margin:7px 0}.meta{font-size:12px;color:#647086}.progress{height:10px;border-radius:10px;background:#e8ecf5;overflow:hidden;margin:12px 0}.bar{height:100%;background:#517cf2;width:0;transition:width .5s}.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px}canvas{width:100%;height:240px}.panel h3{margin:0 0 14px;font-size:17px}pre{background:#101827;color:#cbd6e7;padding:17px;border-radius:10px;font:12px/1.5 Consolas,monospace;overflow:auto;max-height:340px;white-space:pre-wrap;word-break:break-word}.path{font:12px Consolas,monospace;overflow-wrap:anywhere}.foot{font-size:12px;color:#647086;margin:20px 0}.warn{color:#b33b32}.panel{margin-bottom:16px}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:8px;border-bottom:1px solid #e8ecf3}@media(max-width:750px){.grid{grid-template-columns:1fr 1fr}.cols{grid-template-columns:1fr}.wrap{padding:16px}.head{align-items:flex-start}}
</style><div class="wrap"><div class="head"><div><div class="sub">PROJECT_GPT · LOCAL GPU</div><h1>Tiến độ huấn luyện bóng đá</h1><div class="sub" id="run">Đang kết nối…</div></div><div class="pill" id="state">Đang tải</div></div>
<div class="grid"><div class="card"><div class="label">EPOCH HIỆN TẠI</div><div class="value" id="epoch">—</div><div class="meta" id="epmeta">Chưa có validation</div></div><div class="card"><div class="label">THỜI GIAN TRAIN</div><div class="value" id="elapsed">—</div><div class="meta" id="deadline">Ngân sách 4 giờ</div></div><div class="card"><div class="label">mAP50–95 · VAL</div><div class="value" id="map">—</div><div class="meta" id="best">Chọn model bằng val trận 9</div></div><div class="card"><div class="label">GPU</div><div class="value" id="gpu">—</div><div class="meta" id="vram">RTX 4060 · 8 GB</div></div></div>
<div class="panel"><div style="display:flex;justify-content:space-between"><b id="phase">Train</b><span class="sub" id="pct">—</span></div><div class="progress"><div class="bar" id="bar"></div></div><div class="meta" id="batch">—</div></div>
<div class="cols"><div class="panel"><h3>Chất lượng trên validation</h3><canvas id="ap"></canvas><div class="meta">Xanh: mAP50 · Tím: mAP50–95. Cập nhật sau mỗi epoch.</div></div><div class="panel"><h3>Box loss</h3><canvas id="loss"></canvas><div class="meta">Xanh: train · Cam: validation. Giá trị thấp hơn thường tốt hơn.</div></div></div>
<div class="panel"><h3>Epoch đã hoàn thành</h3><div style="overflow:auto"><table><thead><tr><th>Epoch</th><th>mAP50</th><th>mAP50–95</th><th>Precision</th><th>Recall</th></tr></thead><tbody id="rows"></tbody></table></div></div>
<div class="panel"><h3>Log trực tiếp</h3><pre id="log">Chưa có log</pre></div><div class="panel"><h3>Đường dẫn output</h3><div class="path" id="path">—</div><div class="foot">best.pt / last.pt và results.csv nằm trong train/. Sau train worker tự đánh giá và tạo video elip trong evaluation/. Trận 8 là bộ hồi quy đã dùng trước đây.</div></div><div class="foot" id="updated">Tự cập nhật mỗi 3 giây · Chỉ đọc, không ảnh hưởng job train.</div></div>
<script>
const $=id=>document.getElementById(id),fmt=x=>Number.isFinite(Number(x))?Number(x).toFixed(3):'—';
function chart(id,rows,keys,colors){const c=$(id),r=c.getBoundingClientRect(),dpi=devicePixelRatio||1;c.width=r.width*dpi;c.height=240*dpi;const ctx=c.getContext('2d');ctx.scale(dpi,dpi);const w=r.width,h=240,L=42,R=12,T=15,B=28;ctx.clearRect(0,0,w,h);if(!rows.length){ctx.fillStyle='#647086';ctx.fillText('Chờ epoch đầu tiên hoàn thành validation…',20,110);return}const values=keys.flatMap(k=>rows.map(x=>Number(x[k])).filter(Number.isFinite));let max=Math.max(...values)*1.1||1;ctx.font='11px system-ui';for(let i=0;i<5;i++){const y=T+(h-T-B)*i/4;ctx.strokeStyle='#e7ebf3';ctx.beginPath();ctx.moveTo(L,y);ctx.lineTo(w-R,y);ctx.stroke();ctx.fillStyle='#647086';ctx.fillText((max*(1-i/4)).toFixed(2),3,y+4)}keys.forEach((key,j)=>{ctx.strokeStyle=colors[j];ctx.lineWidth=2;ctx.beginPath();rows.forEach((x,i)=>{let xx=L+(w-L-R)*i/Math.max(rows.length-1,1),yy=h-B-Number(x[key])/max*(h-T-B);if(i===0)ctx.moveTo(xx,yy);else ctx.lineTo(xx,yy);ctx.fillStyle=colors[j];ctx.fillRect(xx-2,yy-2,4,4)});ctx.stroke()});ctx.fillStyle='#647086';ctx.fillText('Epoch 1',L,h-5);ctx.fillText('Epoch '+rows.at(-1).epoch,Math.max(L,w-75),h-5)}
async function refresh(){try{const d=await(await fetch('/api/status',{cache:'no-store'})).json();$('run').textContent=d.run_id+' · YOLO11s / img1280 / batch '+d.batch;const names={training:'Đang train',evaluating:'Đang đánh giá',completed:'Hoàn thành',failed:'Có lỗi',preparing_main:'Chuẩn bị dataset',smoke_training:'Smoke test',smoke_evaluation:'Kiểm tra pipeline',stopped:'Đã dừng'};$('state').textContent=names[d.state]||d.state;$('state').classList.toggle('warn',d.state==='failed'||!d.alive);$('epoch').textContent=d.current_epoch||'—';$('epmeta').textContent=d.rows.length+' epoch đã lưu';$('elapsed').textContent=d.elapsed_minutes==null?'—':Math.floor(d.elapsed_minutes/60)+'h '+Math.floor(d.elapsed_minutes%60)+'m';$('deadline').textContent=d.eta?'Mốc train dự kiến '+new Intl.DateTimeFormat('vi-VN',{timeZone:'Asia/Ho_Chi_Minh',hour:'2-digit',minute:'2-digit'}).format(new Date(d.eta))+' · chưa gồm đánh giá':'Ngân sách 4 giờ';let last=d.rows.at(-1);$('map').textContent=last?fmt(last['metrics/mAP50-95(B)']):'—';$('best').textContent=d.rows.length?'Tốt nhất '+fmt(Math.max(...d.rows.map(x=>Number(x['metrics/mAP50-95(B)'])))):'Chờ validation đầu tiên';$('gpu').textContent=d.gpu?d.gpu.util+'%':'—';$('vram').textContent=d.gpu?d.gpu.memory+' MiB VRAM · '+d.gpu.temp+'°C':'RTX 4060 · 8 GB';$('phase').textContent=d.alive?(names[d.state]||d.state):'Worker đã kết thúc';$('pct').textContent=d.batch_progress?d.batch_progress.percent+'% epoch hiện tại':'Cập nhật theo log';$('bar').style.width=(d.batch_progress?d.batch_progress.percent:0)+'%';$('batch').textContent=d.batch_progress?'Batch '+d.batch_progress.done+' / '+d.batch_progress.total+' · '+d.counts.train+' ảnh train · '+d.counts.val+' ảnh val':'Đang chờ log batch';$('path').textContent=d.run_dir;let text=d.log||'';if(d.error)text=d.error+'\n'+text;$('log').textContent=text;const el=$('log');el.scrollTop=el.scrollHeight;$('rows').replaceChildren();for(const row of d.rows.slice(-8)){const tr=document.createElement('tr');for(const k of ['epoch','metrics/mAP50(B)','metrics/mAP50-95(B)','metrics/precision(B)','metrics/recall(B)']){const td=document.createElement('td');td.textContent=k==='epoch'?row[k]:fmt(row[k]);tr.appendChild(td)}$('rows').appendChild(tr)}chart('ap',d.rows,['metrics/mAP50(B)','metrics/mAP50-95(B)'],['#4c7cf0','#a070dd']);chart('loss',d.rows,['train/box_loss','val/box_loss'],['#4c7cf0','#f29a54']);$('updated').textContent='Cập nhật '+new Intl.DateTimeFormat('vi-VN',{timeZone:'Asia/Ho_Chi_Minh',hour:'2-digit',minute:'2-digit',second:'2-digit'}).format(new Date())+' · tự làm mới mỗi 3 giây'}catch(e){$('state').textContent='Mất kết nối';$('updated').textContent='Không đọc được server local: '+e.message}}
refresh();setInterval(refresh,3000);window.addEventListener('resize',refresh);
</script></html>'''

GPU_CACHE={"time":0,"value":None}


def alive(pid):
    if not pid:return False
    k=ctypes.windll.kernel32;k.OpenProcess.restype=ctypes.c_void_p
    k.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong)]
    k.CloseHandle.argtypes=[ctypes.c_void_p]
    h=k.OpenProcess(0x1000,False,int(pid))
    if not h:return False
    value=ctypes.c_ulong();ok=k.GetExitCodeProcess(h,ctypes.byref(value));k.CloseHandle(h)
    return bool(ok) and value.value==259


def snapshot(config):
    run=Path(config['workspace'])/'project_GPT/runs'/config['run_id']
    try:state=json.loads((run/'status.json').read_text(encoding='utf-8'))
    except (OSError,json.JSONDecodeError):state={}
    log=''
    try:
        with (run/'worker.log').open('rb') as f:
            f.seek(0,2);length=f.tell();f.seek(max(0,length-16000));log=f.read().decode('utf-8',errors='replace')
        log=re.sub(r'\x1b\[[0-9;]*[a-zA-Z]','',log)
    except OSError:pass
    rows=[]
    try:
        with (run/'train/results.csv').open(encoding='utf-8') as f:rows=list(csv.DictReader(f))
    except OSError:pass
    rows=[r for r in rows if r.get('epoch')]
    matches=re.findall(r'(\d+)/(\d+)\s+[\d.]+G[^\r\n]*?:\s*(\d+)%[^\r\n]*?\s(\d+)/(\d+)',log)
    batch=None
    if matches:
        e,_,pc,done,total=matches[-1];batch=dict(epoch=int(e),percent=int(pc),done=int(done),total=int(total))
    if time.time()-GPU_CACHE['time']>10:
        try:
            r=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3,creationflags=subprocess.CREATE_NO_WINDOW)
            memory,util,temp=r.stdout.strip().splitlines()[0].split(',')
            GPU_CACHE.update(time=time.time(),value=dict(memory=memory.strip(),util=util.strip(),temp=temp.strip()))
        except Exception:GPU_CACHE.update(time=time.time(),value=None)
    start=state.get('training_started_at') if state.get('main_training_started') else None
    elapsed=eta=None
    if start:
        timestamp=datetime.fromisoformat(start).timestamp();elapsed=(time.time()-timestamp)/60
        eta=datetime.fromtimestamp(timestamp+config['train_hours']*3600).astimezone().isoformat()
    return dict(run_id=config['run_id'],run_dir=str(run),state=state.get('state','starting'),alive=alive(state.get('pid')),
                current_epoch=batch['epoch'] if batch else state.get('epoch'),batch=config['batch'],counts=state.get('counts',{}),
                elapsed_minutes=elapsed,eta=eta,rows=rows,batch_progress=batch,gpu=GPU_CACHE['value'],
                error=state.get('error'),log='\n'.join(log.splitlines()[-35:]))


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--port',type=int,default=8799);args=p.parse_args()
    config=json.loads(Path(args.config).read_text(encoding='utf-8'))
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.split('?')[0]=='/api/status':
                data=json.dumps(snapshot(config),ensure_ascii=False).encode('utf-8');kind='application/json; charset=utf-8'
            elif self.path=='/':data=HTML.encode('utf-8');kind='text/html; charset=utf-8'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler);server.timeout=1
    deadline=time.monotonic()+12*3600
    while time.monotonic()<deadline:server.handle_request()
    server.server_close()


if __name__=='__main__':main()
