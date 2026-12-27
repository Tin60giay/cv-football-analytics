"""Independent local supervisor: recover training, publish videos, retry evaluation.

No OpenAI/Codex API calls. Does not modify or terminate active training.
"""
from pathlib import Path
import argparse
import csv
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time


def atomic_json(path, value):
    staged=path.with_suffix('.supervisor.tmp')
    staged.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    for attempt in range(20):
        try:os.replace(staged,path);return
        except PermissionError:
            if attempt==19:raise
            time.sleep(.05)


def pid_alive(pid):
    if not pid:return False
    kernel=ctypes.windll.kernel32
    kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    handle=kernel.OpenProcess(0x1000,False,int(pid))
    if not handle:return False
    code=ctypes.c_ulong()
    kernel.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong)]
    ok=kernel.GetExitCodeProcess(handle,ctypes.byref(code))
    kernel.CloseHandle(handle)
    return bool(ok) and code.value==259


def publish_videos(run, folder, clips):
    folder.mkdir(parents=True,exist_ok=True)
    published=[]
    for seq in clips:
        source=run/'evaluation'/f'{seq}_ellipse.mp4'
        # People CSV is created only after VideoWriter.release(). Do not advertise a video still being written.
        marker=run/'evaluation'/f'{seq}_people.csv'
        dest=folder/source.name
        if not source.exists() or not marker.exists() or source.stat().st_size<1024:continue
        before=source.stat()
        if marker.stat().st_mtime_ns < before.st_mtime_ns:continue
        if dest.exists() and dest.stat().st_size==before.st_size and dest.stat().st_mtime_ns==before.st_mtime_ns:
            published.append(str(dest));continue
        # Independent copies protect already published videos if an evaluation retry rerenders its source.
        staged=dest.with_suffix('.mp4.part');shutil.copy2(source,staged)
        after=source.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):continue
        os.replace(staged,dest)
        published.append(str(dest))
    return published


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
    cp=Path(args.config).resolve();config=json.loads(cp.read_text(encoding='utf-8'))
    root=Path(config['workspace']);project=root/'project_GPT';run=project/'runs'/config['run_id']
    folder=project/'videos'/config['run_id'];folder.mkdir(parents=True,exist_ok=True)
    # Separate lock protects against duplicate supervisors. Worker keeps its own lock.
    import msvcrt
    with open(run/'supervisor.lock','a+b') as lock:
        lock.seek(0)
        if (run/'supervisor.lock').stat().st_size==0:lock.write(b'1');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        retries=0;training_retries=0;deadline=time.monotonic()+12*3600
        receipt=run/'supervisor_status.json'
        if receipt.exists():
            previous=json.loads(receipt.read_text(encoding='utf-8'))
            retries=previous.get('evaluation_retries',0)
            training_retries=previous.get('training_retries',0)
        try:
            while time.monotonic()<deadline:
                try:state=json.loads((run/'status.json').read_text(encoding='utf-8'))
                except (OSError,json.JSONDecodeError):state={}
                videos=publish_videos(run,folder,config['demo_clips'])
                alive=pid_alive(state.get('pid'))
                current=dict(pid=os.getpid(),state='watching',worker_alive=alive,worker_state=state.get('state'),
                             videos_dir=str(folder),published_videos=videos,evaluation_retries=retries,
                             training_retries=training_retries,
                             requires_codex=False,updated_unix=time.time())
                if state.get('state') in ('completed','stopped') and not alive:
                    if len(videos)==len(config['demo_clips']) and (run/'REPORT.md').exists():
                        # Correct counters from the actual artifact, without changing any measured metric.
                        summary=json.loads((run/'training_summary.json').read_text(encoding='utf-8'))
                        with open(Path(summary['run_dir'])/'results.csv',encoding='utf-8') as stream:
                            actual=sum(1 for _ in csv.DictReader(stream))
                        old=summary['epochs_done'];summary['epochs_done']=actual
                        atomic_json(run/'training_summary.json',summary)
                        state['epoch']=actual;state['videos_dir']=str(folder);state['published_videos']=videos
                        atomic_json(run/'status.json',state)
                        report=run/'REPORT.md'
                        text=report.read_text(encoding='utf-8').replace(f'Train {old} epoch,',f'Train {actual} epoch,')
                        report.write_text(text,encoding='utf-8')
                        current['state']='completed';atomic_json(run/'supervisor_status.json',current)
                        atomic_json(folder/'ready.json',dict(run_id=config['run_id'],videos=videos,report=str(report),requires_codex=False))
                        return
                if not alive and (run/'training_summary.json').exists() and retries<2:
                    retries+=1;current['state']='retrying_evaluation';current['evaluation_retries']=retries
                    atomic_json(run/'supervisor_status.json',current)
                    log=run/f'evaluation_retry_{retries}.log'
                    with log.open('w',encoding='utf-8') as stream:
                        result=subprocess.run([str(project/'.venv/Scripts/python.exe'),'-u',str(project/'scripts/finish_evaluation.py'),
                                               '--config',str(cp)],cwd=str(root),stdout=stream,stderr=subprocess.STDOUT,
                                              creationflags=subprocess.CREATE_NO_WINDOW,timeout=7200)
                    continue
                if not alive and state and not (run/'training_summary.json').exists() and training_retries<2 and (run/'train/weights/last.pt').exists() and not (run/'STOP_REQUESTED').exists():
                    training_retries+=1
                    current.update(state='recovering_training',training_retries=training_retries)
                    atomic_json(run/'supervisor_status.json',current)
                    # Keep config.json as the original experiment; record resource overrides separately.
                    override=dict(workers=0,reason='Automatic checkpoint recovery after worker failure',recovery_number=training_retries)
                    if training_retries==2:override['batch']=2
                    atomic_json(run/'runtime_overrides.json',override)
                    if (run/'error.txt').exists():shutil.copy2(run/'error.txt',run/f'training_failure_{training_retries}.txt')
                    with (run/f'training_recovery_{training_retries}.log').open('w',encoding='utf-8') as stream:
                        subprocess.run([str(project/'.venv/Scripts/python.exe'),'-u',str(project/'scripts/run_experiment.py'),
                                        '--config',str(cp)],cwd=str(root),stdout=stream,stderr=subprocess.STDOUT,
                                       creationflags=subprocess.CREATE_NO_WINDOW,timeout=18000)
                    continue
                if not alive and state:
                    current['state']='attention_needed';current['reason']='Worker stopped before train completion or evaluation retries failed; inspect worker/error/retry logs'
                    atomic_json(run/'supervisor_status.json',current);return
                atomic_json(run/'supervisor_status.json',current)
                time.sleep(10)
            atomic_json(run/'supervisor_status.json',dict(pid=os.getpid(),state='timeout',videos_dir=str(folder),requires_codex=False))
        finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':main()
