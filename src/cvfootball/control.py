from __future__ import annotations

import ctypes
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .data import atomic_json


def pid_alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return bool(ok) and code.value == 259
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def launch(config_path):
    cp = Path(config_path).resolve()
    config = json.loads(cp.read_text(encoding="utf-8"))
    root = Path(config["workspace"])
    run = root / "project_GPT/runs" / config["run_id"]
    run.mkdir(parents=True, exist_ok=True)
    state = run / "status.json"
    if (run / "STOP_REQUESTED").exists():
        previous = json.loads(state.read_text(encoding="utf-8")) if state.exists() else {}
        return dict(already_stopped=True, message="Local run stopped by user; remove STOP_REQUESTED only when explicitly resuming", **previous)
    if state.exists():
        previous = json.loads(state.read_text(encoding="utf-8"))
        if pid_alive(previous.get("pid")):
            return dict(already_running=True, **previous)
        if previous.get("state") == "completed":
            return dict(already_completed=True, **previous)
    receipt_path = run / "launch.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if pid_alive(receipt.get("pid")):
            return dict(already_running=True, **receipt)
    python = root / "project_GPT/.venv/Scripts/python.exe"
    if not python.exists():
        python = Path(sys.executable)
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "YOLO_AUTOINSTALL": "False",
           "PYTHONPATH": str(root / "project_GPT/src")}
    args=[str(python),"-u",str(root/"project_GPT/scripts/run_experiment.py"),"--config",str(cp)]
    if os.name == "nt":
        # WMI hosts the process outside the notebook's descendant tree. Jupyter on Windows may
        # terminate descendants even with DETACHED_PROCESS/BREAKAWAY flags at kernel shutdown.
        literal=lambda s: "'"+s.replace("'","''")+"'"
        command=subprocess.list2cmdline(args)
        ps=("$ErrorActionPreference='Stop'; "
            "$startup=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; "
            "$created=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{"
            f"CommandLine={literal(command)};CurrentDirectory={literal(str(root))};ProcessStartupInformation=$startup"+"}; "
            "if($created.ReturnValue -ne 0){throw ('WMI process creation failed: '+$created.ReturnValue)}; "
            "$created.ProcessId")
        encoded=base64.b64encode(ps.encode("utf-16le")).decode("ascii")
        result=subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-EncodedCommand",encoded],
                              capture_output=True,text=True,creationflags=subprocess.CREATE_NO_WINDOW,check=True)
        launched_pid=int(result.stdout.strip())
        proc=None
    else:
        log=open(run/"worker.log","a",encoding="utf-8")
        proc=subprocess.Popen(args,cwd=str(root),env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        launched_pid=proc.pid
        log.close()
    # Worker owns status.json. This file provides an immediate launch receipt without racing its updates.
    receipt = dict(pid=launched_pid, state="launched", run_dir=str(run), config=str(cp))
    atomic_json(run / "launch.json", receipt)
    for _ in range(30):
        if state.exists():
            current = json.loads(state.read_text(encoding="utf-8"))
            if pid_alive(current.get("pid")):
                return current
        if (proc is not None and proc.poll() is not None) or not pid_alive(launched_pid):
            raise RuntimeError(f"Worker exited at launch; inspect {run / 'worker.log'}")
        time.sleep(.5)
    return receipt


def status(config_path):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    run = Path(config["workspace"]) / "project_GPT/runs" / config["run_id"]
    p = run / "status.json"
    result = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if not result and (run / "launch.json").exists():
        result = json.loads((run / "launch.json").read_text(encoding="utf-8"))
    result["process_alive"] = pid_alive(result.get("pid"))
    if result.get("main_training_started"):
        # Read completed epoch count directly, including framework callbacks during final validation.
        csv=run/"train/results.csv"
        result["metrics_stage"]="main_validation" if csv.exists() else "main_pending_first_validation"
        if csv.exists():
            import pandas as pd
            try:
                history=pd.read_csv(csv)
                if len(history):
                    result["completed_epochs"]=len(history)
                    result["metrics"]={k:float(history.iloc[-1][k]) for k in history if k.startswith("metrics/")}
            except (pd.errors.EmptyDataError,pd.errors.ParserError):pass
        else:
            result["metrics"]={}
            result["best_checkpoint"]=None
    if result.get("state") not in {"completed", "failed", "stopped"} and result and not result["process_alive"]:
        result["warning"] = "Worker is no longer running; inspect worker.log and checkpoints before restarting"
    return result


def request_stop(config_path):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    run = Path(config["workspace"]) / "project_GPT/runs" / config["run_id"]
    (run / "STOP_REQUESTED").write_text("Stop at next safe training boundary", encoding="utf-8")
    return str(run / "STOP_REQUESTED")
