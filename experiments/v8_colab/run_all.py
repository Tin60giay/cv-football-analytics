"""Run independent stages in separate processes so GPU memory is reclaimed."""
import os,sys,subprocess,json,time,zipfile,shutil
from pathlib import Path
root=Path(__file__).resolve().parent
cfg=json.loads((root/'config.json').read_text())
out=Path(cfg['output'])
out.mkdir(exist_ok=True,parents=True)
logdir=out/'logs'
logdir.mkdir(exist_ok=True)
status={}
def save():
    tmp=out/'status.tmp'
    tmp.write_text(json.dumps(status,indent=2))
    tmp.replace(out/'status.json')

def step(*args):
    name='_'.join(args).replace('.py','')
    status[name]={'state':'running'}
    save()
    start=time.time()
    print('▶',name,flush=True)
    dest=logdir/(name+'.log')
    with dest.open('a',encoding='utf8') as log:
        for trial in [[],['1']]:
            p=subprocess.Popen([sys.executable,'-u',*args,*trial],cwd=root,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace')
            last=0
            for line in p.stdout:
                line=line.strip()
                if not line:continue
                progress='it/s' in line or 's/it' in line or ('%' in line and '/' in line)
                if progress and time.time()-last<60:continue
                if progress:last=time.time()
                log.write(line+'\n')
                if len(line)<450 and not line.startswith('Downloading '):print(line,flush=True)
                if '[Drive]' in line:log.flush()
            code=p.wait()
            if code!=42 or args[0]!='train.py' or len(args)<2 or args[1]=='prepare' or trial:break
            print('Hết VRAM, thử lại với batch 1',flush=True)
    status[name]=dict(state='complete' if code==0 else 'failed',seconds=round(time.time()-start,1),code=code)
    save()
    if code:print('FAILED',name,dest,flush=True)
    return code==0

if not step('train.py','prepare'):raise SystemExit('Không thể chuẩn bị dữ liệu. Xem logs/train_prepare.log')
ready=[]
for tag in ['V7','M','P2','L','E']:
    if tag in ['M','L','P2'] and not step('train.py',tag):continue
    if step('evaluate.py','detect',tag):ready.append(tag)
# Each tracker consumes the same detection cache.
for tag in ready:
    if tag!='P2':
        for mode in ['bot','deep']:step('evaluate.py',mode,tag)
if ready:step('evaluate.py','report',*ready)
tmp=root/'tables.zip'
with zipfile.ZipFile(tmp,'w',compression=8) as z:
    for pattern in ['*.csv','*.json','*/results.csv','*/done.json','*/detections/*.json']:
        for f in out.glob(pattern):z.write(f,f.relative_to(out))
shutil.copyfile(tmp,out/'tables.zip')
failed=[k for k,v in status.items() if v['state']!='complete']
print('Output',out,'Failed:',failed,flush=True)
if failed or len(ready)!=5:raise SystemExit(1)
