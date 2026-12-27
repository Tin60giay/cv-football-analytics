"""Retry post-training evaluation from saved best.pt. Never starts training."""
from pathlib import Path
import argparse
import json
import os
import sys

if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
    cp=Path(args.config).resolve();config=json.loads(cp.read_text(encoding='utf-8'))
    root=Path(config['workspace']);run=root/'project_GPT/runs'/config['run_id']
    sys.path.insert(0,str(root/'project_GPT/src'));os.environ['YOLO_AUTOINSTALL']='False';os.environ['MPLBACKEND']='Agg'
    from cvfootball.control import pid_alive
    state=json.loads((run/'status.json').read_text(encoding='utf-8'))
    if pid_alive(state.get('pid')):
        raise RuntimeError('Training worker is still alive; do not run another evaluation on its GPU')
    from cvfootball.experiment import Experiment,now
    from cvfootball.data import atomic_json
    import pandas as pd
    training=json.loads((run/'training_summary.json').read_text(encoding='utf-8'))
    best=Path(training['best'])
    if not best.exists():raise FileNotFoundError(best)
    # The CSV is the authoritative number of completed epochs; final-eval callbacks can advance epoch counters.
    training['epochs_done']=len(pd.read_csv(Path(training['run_dir'])/'results.csv'))
    atomic_json(run/'training_summary.json',training)
    manifest=json.loads((run/'dataset_manifest.json').read_text(encoding='utf-8'))
    experiment=Experiment(cp)
    experiment.lock()
    experiment.state=state
    experiment.state.update(pid=os.getpid(),state='evaluating',evaluation_retry=True)
    try:
        output=experiment.post_evaluate(best,Path(state['data_yaml']),manifest)
        experiment.report(output,training)
        experiment.update(state='stopped' if training.get('stopped_by_user') else 'completed',completed_at=now(),report=str(run/'REPORT.md'))
    except Exception as e:
        experiment.update(state='failed',error=f'{type(e).__name__}: {e}',evaluation_retry=True)
        raise
    finally:
        experiment.lock_handle.close()
