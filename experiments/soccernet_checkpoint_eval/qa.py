"""Local integration checks. Smoke outputs are never reported as model quality."""
import ast
import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile
import zlib

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.stdout.reconfigure(encoding='utf-8')
sys.path[:0] = [str(HERE), str(HERE.parent / 'yolo26_round1/qa_official'), str(HERE.parent / 'yolo26_round1/qa_deps')]
QA = HERE / 'qa_run'
QA.mkdir(exist_ok=True)
config_dir = QA / 'runtime'
config_dir.mkdir(exist_ok=True)
os.environ.update({'YOLO_CONFIG_DIR': str(config_dir), 'USE_TF': '0', 'USE_FLAX': '0', 'MPLBACKEND': 'Agg',
    'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'NUMBA_NUM_THREADS': '2', 'TOKENIZERS_PARALLELISM': 'false'})
import evaluate as worker
import render_helpers as renderer


def verify_notebook():
    nb = json.loads((PROJECT / 'notebooks/13_soccernet_checkpoint_evaluation_kaggle.ipynb').read_text(encoding='utf-8'))
    import nbformat
    nbformat.validate(nbformat.from_dict(nb))
    cfg = None
    payload = None
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        tree = ast.parse(cell['source'])
        for n in ast.walk(tree):
            assert not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'train'), 'Training call forbidden'
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
                if 'PAYLOAD' in names:
                    payload = ast.literal_eval(stmt.value)
                if 'CONFIG' in names:
                    namespace = {'MAKE_VIDEOS': True, 'VIDEO_SECONDS': 30}
                    exec(compile(ast.Module(body=[stmt], type_ignores=[]), '<config>', 'exec'), namespace)
                    cfg = namespace['CONFIG']
    for name, encoded in payload.items():
        assert zlib.decompress(base64.b64decode(encoded)) == (HERE / name).read_bytes(), name
    for name in ['evaluate.py', 'render_helpers.py']:
        tree = ast.parse((HERE / name).read_text(encoding='utf-8'))
        assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'train' for n in ast.walk(tree))
    index = worker.read(HERE / 'asset_index.json')
    expected = {0: 2, 1: 1, 2: 3, 3: 0}
    for row in index['files']:
        if row['path'].startswith('dataset/labels/'):
            relative = Path(row['path']).relative_to('dataset')
            original = PROJECT / 'datasets/soccernet_/c8855698dee5' / relative
            old = original.read_text().splitlines()
            new = base64.b64decode(row['embedded']).decode().splitlines()
            assert len(old) == len(new)
            for a, b in zip(old, new):
                af, bf = a.split(), b.split()
                assert expected[int(af[0])] == int(bf[0]) and af[1:] == bf[1:]
    print('[QA] notebook, embedded sources, no-training guard and ALL 1570 label remaps OK', flush=True)
    return cfg


def inputs(cfg):
    mount = QA / 'input'
    mount.mkdir(exist_ok=True)
    for split in ['train', 'test']:
        archive = mount / (split + '.zip')
        if not archive.exists():
            os.link(PROJECT.parent / 'data/SoccerNet/tracking' / (split + '.zip'), archive)
    archives = {
        'yolov8x': ('ellipse_20261015_052431_model_and_videos.zip', 'weights/best.pt'),
        'yolo26s': ('yolo26_round1_v10_seed42_results.zip', 'models/yolo26s/train/weights/best.pt'),
        'yolo26m': ('yolo26_round1_v10_seed42_results.zip', 'models/yolo26m/train/weights/best.pt'),
    }
    cfg['input_root'] = str(mount)
    for name, (filename, member) in archives.items():
        target = mount / name / 'best.pt'
        target.parent.mkdir(exist_ok=True)
        if not target.exists():
            with zipfile.ZipFile(Path(os.environ.get('DOWNLOADS_DIR', str(PROJECT / 'downloads'))) / filename) as z:
                target.write_bytes(z.read(member))
        cfg['model_paths'][name] = str(target.parent)
    root = QA / 'full_prepare'
    root.mkdir(exist_ok=True)
    (root / 'code').mkdir(exist_ok=True)
    shutil.copy2(HERE / 'asset_index.json', root / 'code/asset_index.json')
    worker.prepare_mounted(root, cfg)
    assert worker.read(root / 'active_models.json') == worker.MODELS
    print('[QA] actual raw test.zip -> 1570 images/labels + all 2250 demo frames + 3 checkpoints verified', flush=True)
    return root


def smoke(root, cfg):
    import cv2
    import torch
    import ultralytics
    ffmpeg = PROJECT / 'kaggle/qa/py314_numpy2_venv/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe'
    bindir = QA / 'bin'
    bindir.mkdir(exist_ok=True)
    shutil.copy2(ffmpeg, bindir / 'ffmpeg.exe')
    os.environ['PATH'] = str(bindir) + os.pathsep + os.environ['PATH']
    assert ultralytics.__version__ == '8.4.174'
    cap = renderer.open_capture(root / 'assets/SNMOT-136')
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 750 and cap.get(cv2.CAP_PROP_FPS) == 25
    assert cap.read()[0]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 749)
    assert cap.read()[0] and not cap.read()[0]
    cap.release()
    cfg = copy.deepcopy(cfg)
    cfg['imgsz'] = 640  # API smoke only, not model-quality comparison
    cfg['workers'] = 0
    cfg['video_seconds'] = .2
    cfg['benchmark_frames'] = 10
    cfg['warmup_frames'] = 1
    cfg['videos'] = ['SNMOT-136']
    cfg['calibration_sample_frames'] = 2
    cfg['calibration_max_crops'] = 16
    target = QA / 'smoke_v2'
    target.mkdir(exist_ok=True)
    for folder in ['assets', 'models', 'evidence', 'logs', 'code']:
        (target / folder).mkdir(exist_ok=True)
    if not (target / 'assets/SNMOT-136').exists():
        shutil.copytree(root / 'assets/SNMOT-136', target / 'assets/SNMOT-136')
    for split in ['val', 'test']:
        for kind, ext in [('images', 'jpg'), ('labels', 'txt')]:
            dst = target / 'dataset' / kind / split
            dst.mkdir(parents=True, exist_ok=True)
            for src in sorted((root / 'dataset' / kind / split).glob('*.' + ext))[:2]:
                shutil.copy2(src, dst / src.name)
    import yaml
    (target / 'data.yaml').write_text(yaml.safe_dump({'path': str(target / 'dataset'), 'train': None, 'val': 'images/val', 'test': 'images/test', 'names': worker.NAMES}))
    worker.COUNTS = {'val': 2, 'test': 2}
    for name in worker.MODELS:
        dst = target / 'models' / name / 'weights'
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / 'models' / name / 'weights/best.pt', dst / 'best.pt')
    worker.save(target / 'config.json', cfg)
    worker.preflight(target, cfg)
    for name in worker.MODELS:
        worker.evaluate(target, cfg, name)
        worker.benchmark(target, cfg, name)
    # One actual model through complete SigLIP -> tracker -> ellipse/ball -> H.264 path.
    ffmpeg = PROJECT / 'kaggle/qa/py314_numpy2_venv/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe'
    bindir = QA / 'bin'
    bindir.mkdir(exist_ok=True)
    shutil.copy2(ffmpeg, bindir / 'ffmpeg.exe')
    os.environ['PATH'] = str(bindir) + os.pathsep + os.environ['PATH']
    renderer.video(target, cfg, 'yolo26s')
    worker.save(target / 'status.json', {'qa_only': True})
    worker.report(target, cfg)
    worker.package(target, cfg)
    with zipfile.ZipFile(target.parent / (target.name + '_results.zip')) as z:
        assert z.testzip() is None
        assert 'report/REPORT.md' in z.namelist()
        assert len([n for n in z.namelist() if n.endswith('best.pt')]) == 3
        assert any(n.endswith('.mp4') for n in z.namelist())
        assert not any(n.startswith(('dataset/', 'assets/')) for n in z.namelist())
    for name in worker.MODELS:
        assert worker.digest(target / 'models' / name / 'weights/best.pt') == worker.digest(root / 'models' / name / 'weights/best.pt')
    worker.save(QA / 'verification.json', {'state': 'passed', 'scope': 'full real input preparation; 3 real checkpoint preflights at 640; 6 two-image validation API smoke passes; 3 benchmarks; one 5-frame team/tracking/ball/H264 render; output ZIP CRC and hashes', 'not_claimed': 'Full Kaggle/T4 run or full-dataset accuracy. Smoke subset is not representative.'})
    print('[QA] PASS: actual checkpoints, eval, benchmark, team/tracker/ball video, report, ZIP; no weights changed', flush=True)


if __name__ == '__main__':
    cfg = verify_notebook()
    root = inputs(cfg)
    if '--prepare-only' not in sys.argv:
        smoke(root, cfg)
