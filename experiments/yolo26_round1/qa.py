"""Meaningful local checks; smoke uses one local GPU, never claims a 2-T4 benchmark."""
from pathlib import Path
import argparse
import ast
import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import zipfile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "qa_official"), str(HERE / "qa_deps")]
os.environ.update({"MPLBACKEND": "Agg", "USE_TF": "0", "USE_FLAX": "0", "OMP_NUM_THREADS": "2", "NUMBA_NUM_THREADS": "2"})
import round1 as worker
import build_notebook


def config():
    notebook = json.loads(build_notebook.OUT.read_text(encoding="utf-8"))
    namespace = {"Path": Path}
    # Extract only pure configuration literals; never execute or print the credential cell.
    source = notebook["cells"][1]["source"]
    for statement in ast.parse(source).body:
        if not isinstance(statement, ast.Assign):
            continue
        names = [t.id for t in statement.targets if isinstance(t, ast.Name)]
        if not set(names) & {"EPOCHS", "IMGSZ", "BATCH_PER_MODEL", "VIDEO_SECONDS", "RESUME_INTERRUPTED", "DATA_INPUT", "CONFIG"}:
            continue
        exec(compile(ast.Module(body=[statement], type_ignores=[]), "config", "exec"), namespace)
    return namespace["CONFIG"]


def fixture(root):
    root.mkdir(exist_ok=True, parents=True)
    cfg = config()
    worker.save(root / "config.json", cfg)
    shutil.copy2(HERE / "baseline_yolov8x.json", root / "baseline_yolov8x.json")
    worker.save(root / "evidence/dataset_manifest.json", {"instances": {s: dict(zip(worker.NAMES, [1, 2, 20, 3])) for s in worker.COUNTS}})
    return cfg


class Checks(unittest.TestCase):
    def test_siglip_tokenizer_dependencies_declared(self):
        requirements = (HERE/'requirements.txt').read_text(encoding='utf-8')
        self.assertIn('sentencepiece==0.2.0', requirements.splitlines())
        self.assertIn('protobuf==4.25.3', requirements.splitlines())
        import sentencepiece
        from google.protobuf import __version__ as protobuf_version
        self.assertEqual(sentencepiece.__version__, '0.2.0')
        self.assertEqual(protobuf_version, '4.25.3')

    def test_amp_cache_with_official_wheel(self):
        import ultralytics
        from unittest.mock import patch
        self.assertIn('qa_official', str(Path(ultralytics.__file__).resolve()))
        self.assertEqual(ultralytics.__version__, '8.4.174')
        with tempfile.TemporaryDirectory(prefix='yolo26_amp_') as directory:
            assets = Path(directory)/'assets'
            assets.mkdir()
            (assets/'yolo26n.pt').write_bytes(b'prefetched test checkpoint')
            with patch.object(ultralytics, 'settings', {'weights_dir': 'weights'}):
                target = worker.prepare_amp_cache(assets)
                self.assertEqual(target.read_bytes(), (assets/'yolo26n.pt').read_bytes())
                self.assertEqual(worker.prepare_amp_cache(assets), target)
                target.write_bytes(b'preexisting different user checkpoint')
                with self.assertRaises(RuntimeError):
                    worker.prepare_amp_cache(assets)
                self.assertEqual(target.read_bytes(), b'preexisting different user checkpoint')
            with patch.object(ultralytics, 'settings', {'weights_dir': str(assets)}):
                self.assertEqual(worker.prepare_amp_cache(assets), assets/'yolo26n.pt')

    def test_notebook_and_embedded_runner(self):
        import nbformat
        notebook = nbformat.read(build_notebook.OUT, as_version=4)
        nbformat.validate(notebook)
        namespace = {}
        for cell in notebook.cells:
            if cell.cell_type == "code" and not cell.source.startswith("%%"):
                ast.parse(cell.source)
                if cell.source.startswith("RUNNER_SOURCE ="):
                    exec(cell.source, namespace)
        self.assertEqual(namespace['RUNNER_SOURCE'], (HERE / "round1.py").read_text(encoding="utf-8"))
        # Also parse the nested script used by the isolated Python preflight.
        for cell in notebook.cells:
            if cell.cell_type == "code" and "preflight = r'''" in cell.source:
                for statement in ast.parse(cell.source).body:
                    if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'preflight' for t in statement.targets) and isinstance(statement.value, ast.Constant):
                        import textwrap
                        ast.parse(textwrap.dedent(statement.value.value))

    def test_crop_indexing_and_clean_drawing(self):
        import numpy as np
        import supervision as sv
        frame = np.zeros((250, 400, 3), dtype=np.uint8)
        people = sv.Detections(xyxy=np.array([[30,30,60,160],[-20,0,-5,40],[100,20,130,170]], dtype=float),
                               confidence=np.array([.9,.8,.95]), class_id=np.array([2,2,3]), tracker_id=np.array([10,11,12]))
        crops, indices = worker.player_crops(frame, people)
        self.assertEqual(indices, [0, 2])
        self.assertEqual(len(crops), 2)
        ball = sv.Detections(xyxy=np.array([[250,150,258,158]], dtype=float), confidence=np.array([.9]), class_id=np.array([0]))
        annotated = worker.render_annotation(frame.copy(), people, [0,1,2], ball)
        self.assertGreater(int(annotated[130:180, 230:280].sum()), 0)
        self.assertEqual(annotated.shape, frame.shape)
        self.assertTrue(np.array_equal(worker.render_annotation(frame.copy(), sv.Detections.empty(), [], sv.Detections.empty()), frame))

    def test_parallel_gpu_masks_and_failure_isolation(self):
        import subprocess
        import time
        with tempfile.TemporaryDirectory(prefix="yolo26_coordinator_") as directory:
            root = Path(directory)
            (root / "logs").mkdir()
            (root / "evidence").mkdir()
            fake = '''import argparse, os, pathlib, json, time, sys
p=argparse.ArgumentParser();p.add_argument('stage');p.add_argument('--root');p.add_argument('--model');a=p.parse_args()
r=pathlib.Path(a.root); d=r/'models'/a.model; d.mkdir(parents=True,exist_ok=True)
(d/'gpu.json').write_text(json.dumps({'gpu':os.environ.get('CUDA_VISIBLE_DEVICES')}))
time.sleep(1 if a.model=='yolo26s' else 3)
(d/'finished.txt').write_text('done')
(d/'train_status.json').write_text(json.dumps({'state':'failed' if a.model=='yolo26s' else 'complete'}))
sys.exit(7 if a.model=='yolo26s' else 0)
'''
            (root / "round1.py").write_text(fake)
            notebook = json.loads(build_notebook.OUT.read_text(encoding="utf-8"))
            helpers = next(c['source'] for c in notebook['cells'] if c['cell_type']=='code' and c['source'].startswith('import threading'))
            helpers = helpers.rsplit("run_stage('prepare', download=True)", 1)[0]
            coordinator = next(c['source'] for c in notebook['cells'] if c['cell_type']=='code' and c['source'].startswith('jobs = {}'))
            ns = {'ROOT': root, 'PY': sys.executable, 'CHILD_ENV': os.environ.copy(), 'ROBOFLOW_API_KEY': '',
                  'os': os, 'json': json, 'subprocess': subprocess, 'time': time, 'EPOCHS': 2}
            exec(helpers, ns)
            from ultralytics.utils import get_user_config_dir
            from unittest.mock import patch
            for name in ['coordinator', 'yolo26s', 'yolo26m']:
                env = ns['worker_environment'](name=name)
                self.assertTrue(Path(env['YOLO_CONFIG_DIR']).is_dir())
                with patch.dict(os.environ, {'YOLO_CONFIG_DIR':env['YOLO_CONFIG_DIR']}):
                    self.assertEqual(get_user_config_dir(), Path(env['YOLO_CONFIG_DIR'])/'Ultralytics')
            with contextlib.redirect_stdout(io.StringIO()):
                exec(coordinator, ns)
            for name, gpu in [('yolo26s','0'),('yolo26m','1')]:
                self.assertEqual(worker.read(root/'models'/name/'gpu.json')['gpu'], gpu)
                self.assertTrue((root/'models'/name/'finished.txt').exists())
            status = worker.read(root/'evidence/parallel_training.json')
            self.assertEqual(status['workers']['yolo26s']['exit_code'], 7)
            self.assertEqual(status['workers']['yolo26m']['exit_code'], 0)
            self.assertEqual(ns['READY_MODELS'], ['yolo26m'])

    def test_partial_archive_and_no_cache_or_secrets(self):
        with tempfile.TemporaryDirectory(prefix="yolo26_package_") as directory:
            root = Path(directory)/'experiment'
            cfg = fixture(root)
            (root/'assets').mkdir()
            (root/'assets'/'do_not_export.pt').write_bytes(b'cache')
            (root/'private_notebook.ipynb').write_text('DO_NOT_EXPORT')
            (root/'.env').write_text('DO_NOT_EXPORT')
            weights = root/'models/yolo26s/train/weights'
            weights.mkdir(parents=True)
            (weights/'best.pt').write_bytes(b'partial checkpoint fixture')
            worker.package(root, cfg)
            status = worker.read(root/'export_status.json')
            self.assertFalse(status['complete'])
            self.assertIn('PARTIAL', status['zip'])
            with zipfile.ZipFile(status['zip']) as archive:
                self.assertIn('models/yolo26s/train/weights/best.pt', archive.namelist())
                self.assertIn('report/index.html', archive.namelist())
                self.assertIn('report/pipeline.svg', archive.namelist())
                self.assertNotIn('private_notebook.ipynb', archive.namelist())
                self.assertFalse(any(p.startswith('assets/') for p in archive.namelist()))
                self.assertIsNone(archive.testzip())


def smoke():
    """Exercise real model train/val, heads, GPU timing, video, and ZIP on tiny QA data."""
    import cv2
    import yaml
    import numpy as np
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    root = HERE / "qa_run"
    cfg = fixture(root)
    cfg.update(epochs=1, imgsz=320, batch=2, workers=0, warmup_frames=1, benchmark_frames=12,
               video_seconds=.6, videos=['2e57b9_0.mp4'], calibration_sample_frames=2, calibration_max_crops=24)
    worker.save(root/'config.json', cfg)
    assets = root/'assets'
    assets.mkdir(exist_ok=True)
    source = HERE.parents[1] / 'reproductions/roboflow_soccer/upstream/examples/soccer/data/2e57b9_0.mp4'
    if not (assets/source.name).exists():
        shutil.copy2(source, assets/source.name)
    dataset = root/'synthetic_smoke_dataset'
    cap = cv2.VideoCapture(str(source))
    for split, count in [('train',4),('valid',2),('test',2)]:
        for folder in ['images','labels']:
            (dataset/split/folder).mkdir(parents=True,exist_ok=True)
        for i in range(count):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i*30)
            ok, frame = cap.read()
            assert ok
            cv2.imwrite(str(dataset/split/'images'/f'{i}.jpg'), frame)
            # Deliberately synthetic labels; this only tests code, never accuracy.
            (dataset/split/'labels'/f'{i}.txt').write_text('0 0.5 0.6 0.01 0.02\n1 0.2 0.5 0.03 0.10\n2 0.4 0.5 0.03 0.10\n3 0.7 0.5 0.03 0.10\n')
    cap.release()
    data={'path':str(dataset.resolve()),'train':'train/images','val':'valid/images','test':'test/images','names':worker.NAMES}
    (root/'data_resolved.yaml').write_text(yaml.safe_dump(data))
    old_cwd=Path.cwd()
    try:
        os.chdir(assets)
        for name in ['yolo26n',*worker.MODEL_NAMES]:
            YOLO(name+'.pt')
    finally:
        os.chdir(old_cwd)
    worker.prepare_amp_cache(assets)
    ffmpeg=next((HERE.parents[1]/'kaggle/qa/py314_numpy2_venv/Lib/site-packages/imageio_ffmpeg/binaries').glob('ffmpeg*.exe'))
    binary=root/'bin'
    binary.mkdir(exist_ok=True)
    shutil.copy2(ffmpeg, binary/'ffmpeg.exe')
    os.environ['PATH']=str(binary)+os.pathsep+os.environ['PATH']
    # Bypass ONLY team fitting for the short smoke clip, to avoid network model downloads.
    # Real SigLIP feature extraction has a separate integration check.
    worker.fit_teams=lambda *a,**k:(None,{'status':'QA skipped on 15-frame fixture'})
    for name in worker.MODEL_NAMES:
        worker.train(root,cfg,name)
        worker.evaluate(root,cfg,name)
        worker.benchmark(root,cfg,name)
        worker.video(root,cfg,name)
    worker.package(root,cfg)
    assert worker.read(root/'export_status.json')['complete']
    print('Real single-GPU smoke passed for both models; these synthetic-label scores are NOT a model benchmark.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.smoke:
        smoke()
    else:
        unittest.main(argv=[sys.argv[0]],verbosity=2)
