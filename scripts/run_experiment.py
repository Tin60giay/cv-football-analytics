"""Standalone, console-free worker entry point; module import is safe for Windows spawn."""
from pathlib import Path
import os
import sys

if __name__ == "__main__":
    import argparse
    import json
    import traceback
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",required=True)
    parser.add_argument("--mode",choices=["full","smoke","prepare"],default="full")
    args=parser.parse_args()
    cp=Path(args.config).resolve()
    config=json.loads(cp.read_text(encoding="utf-8"))
    root=Path(config["workspace"])
    run=root/"project_GPT/runs"/config["run_id"]
    run.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(root/"project_GPT/src"))
    os.environ["PYTHONPATH"]=str(root/"project_GPT/src")
    os.environ["PYTHONUTF8"]="1"
    os.environ["YOLO_AUTOINSTALL"]="False"
    os.environ["MPLBACKEND"]="Agg"
    os.chdir(root)
    # Redirect both Python and file descriptors so native library / dataloader output is retained.
    with open(run/"worker.log","a",encoding="utf-8",errors="replace",buffering=1) as log:
        os.dup2(log.fileno(),1)
        os.dup2(log.fileno(),2)
        sys.stdout=sys.stderr=log
        try:
            from cvfootball.experiment import Experiment
            Experiment(cp).run_all(args.mode)
        except Exception:
            traceback.print_exc()
            sys.exit(1)
