"""Evaluation only: compare three existing football checkpoints, never train."""
from __future__ import annotations
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

NAMES = ['ball', 'goalkeeper', 'player', 'referee']
MODELS = ['yolov8x', 'yolo26s', 'yolo26m']
COUNTS = {'val': 1000, 'test': 570}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def safe_extract(archive, target):
    target = Path(target).resolve()
    for info in archive.infolist():
        p = (target / info.filename).resolve()
        if '\\' in info.filename or not p.is_relative_to(target) or (info.external_attr >> 16) & 0o170000 == 0o120000:
            raise ValueError('Unsafe archive member: ' + info.filename)
    archive.extractall(target)


def prepare(root, cfg):
    import yaml
    search = Path(cfg.get('input_root', '/kaggle/input'))
    markers = list(search.rglob('checkpoint_eval_manifest.json'))
    if len(markers) == 1:
        bundle = markers[0].parent
    elif len(markers) > 1:
        raise RuntimeError('Có nhiều input bundle. Chỉ gắn một soccernet_checkpoint_eval_inputs vào notebook.')
    else:
        archives = []
        for p in search.rglob('*.zip'):
            with zipfile.ZipFile(p) as z:
                if 'checkpoint_eval_manifest.json' in z.namelist():
                    archives.append(p)
        if len(archives) != 1:
            raise FileNotFoundError('Add Input file soccernet_checkpoint_eval_inputs.zip (hoặc dataset Kaggle đã giải nén file này), rồi chạy lại cell. Không cần upload riêng best.pt.')
        bundle = root / 'input_bundle'
        with zipfile.ZipFile(archives[0]) as z:
            safe_extract(z, bundle)
    manifest = read(bundle / 'checkpoint_eval_manifest.json')
    if manifest['names'] != NAMES or manifest['counts'] != COUNTS:
        raise ValueError('Input schema/counts mismatch')
    print('[prepare] Verifying input hashes...', flush=True)
    for i, row in enumerate(manifest['files']):
        src = (bundle / row['path']).resolve()
        if not src.is_relative_to(bundle.resolve()) or not src.is_file():
            raise ValueError('Missing/unsafe input: ' + row['path'])
        if src.stat().st_size != row['bytes'] or digest(src) != row['sha256']:
            raise ValueError('Input hash differs: ' + row['path'])
        if (i + 1) % 1000 == 0:
            print(f'[prepare] {i+1}/{len(manifest["files"])} verified', flush=True)
    for split, count in COUNTS.items():
        for kind in ['images', 'labels']:
            folder = root / 'dataset' / kind / split
            folder.mkdir(parents=True, exist_ok=True)
            srcdir = bundle / 'dataset' / kind / split
            suffix = '.jpg' if kind == 'images' else '.txt'
            sources = sorted(srcdir.glob('*' + suffix))
            if len(sources) != count:
                raise ValueError(f'{split}/{kind}: expected {count}, got {len(sources)}')
            for src in sources:
                dst = folder / src.name
                if dst.exists() or dst.is_symlink():
                    if dst.resolve() == src.resolve():
                        continue
                    dst.unlink()
                try:
                    dst.symlink_to(src.resolve())
                except OSError:
                    shutil.copy2(src, dst)
        images = {p.stem for p in (root / 'dataset/images' / split).glob('*.jpg')}
        labels = {p.stem for p in (root / 'dataset/labels' / split).glob('*.txt')}
        if images != labels:
            raise ValueError('Image/label stems differ')
    # Ultralytics requires the train key, but this bundle intentionally has no training split.
    data = {'path': str(root / 'dataset'), 'train': None, 'val': 'images/val', 'test': 'images/test', 'names': NAMES, 'nc': 4}
    (root / 'data.yaml').write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')
    for name in MODELS:
        dst = root / 'models' / name / 'weights'
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundle / 'weights' / name / 'best.pt', dst / 'best.pt')
    assets = root / 'assets'
    assets.mkdir(exist_ok=True)
    for name in cfg['videos']:
        dst = assets / name
        if not dst.exists():
            try:
                dst.symlink_to((bundle / 'demo' / name).resolve(), target_is_directory=True)
            except OSError:
                shutil.copytree(bundle / 'demo' / name, dst)
    save(root / 'evidence/input_manifest.json', manifest)
    save(root / 'evidence/input_verification.json', {'files': len(manifest['files']), 'state': 'verified', 'bundle': str(bundle), 'manifest_sha256': digest(bundle / 'checkpoint_eval_manifest.json')})
    print('[prepare] Ready: 1000 validation + 570 regression images; three best.pt; three demo clips. NO TRAIN.', flush=True)


def prepare_mounted(root, cfg):
    """Use already attached SoccerNet images/archives and model-version folders."""
    import base64
    import yaml
    search = Path(cfg['input_root'])
    index = read(root / 'code/asset_index.json')
    folders = {}
    flat_images = {}
    archives = []
    for p in search.rglob('*'):
        if p.is_dir() and p.name.startswith('SNMOT-') and (p / 'img1').is_dir():
            folders.setdefault(p.name, []).append(p)
        elif p.is_file() and p.suffix.lower() == '.jpg' and p.name.startswith('SNMOT-'):
            flat_images.setdefault(p.name, []).append(p)
        elif p.is_file() and p.suffix.lower() == '.zip':
            archives.append(p)
    zip_handles, zip_lookup = [], {}
    try:
        for p in archives:
            z = zipfile.ZipFile(p)
            zip_handles.append(z)
            for member in z.namelist():
                parts = member.split('/')
                for i, part in enumerate(parts[:-1]):
                    if part.startswith('SNMOT-'):
                        zip_lookup.setdefault('/'.join(parts[i:]), []).append((z, member))
                        break
                if parts[-1].startswith('SNMOT-') and parts[-1].endswith('.jpg'):
                    zip_lookup.setdefault(parts[-1], []).append((z, member))
        print(f'[prepare] Found {len(folders)} extracted sequences and {len(archives)} archives; retrieving exact frames...', flush=True)
        counts = {}
        for i, row in enumerate(index['files']):
            dst = root / row['path']
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and dst.stat().st_size == row['bytes'] and digest(dst) == row['sha256']:
                if (i + 1) % 500 == 0:
                    print(f'[prepare] {i+1}/{len(index["files"])} cached files verified', flush=True)
                continue
            if 'embedded' in row:
                data = base64.b64decode(row['embedded'])
            else:
                key = row['source']
                seq, rel = key.split('/', 1)
                raw_paths = [p / rel for p in folders.get(seq, [])]
                if '/images/' in row['path']:
                    raw_paths += flat_images.get(Path(row['path']).name, [])
                data = None
                for p in raw_paths:
                    if p.is_file() and p.stat().st_size == row['bytes'] and digest(p) == row['sha256']:
                        data = p.read_bytes()
                        break
                if data is None:
                    candidates = zip_lookup.get(key, []) + zip_lookup.get(Path(row['path']).name, [])
                    for z, member in candidates:
                        if z.getinfo(member).file_size != row['bytes']:
                            continue
                        candidate = z.read(member)
                        if hashlib.sha256(candidate).hexdigest() == row['sha256']:
                            data = candidate
                            break
                if data is None:
                    raise FileNotFoundError(f'Không tìm thấy đúng ảnh {key}. Input SoccerNet phải có train.zip + test.zip hoặc thư mục SNMOT-*/img1. Đã tìm trong {search}.')
            if len(data) != row['bytes'] or hashlib.sha256(data).hexdigest() != row['sha256']:
                raise ValueError('Source hash mismatch: ' + row['path'])
            dst.write_bytes(data)
            if (i + 1) % 500 == 0:
                print(f'[prepare] {i+1}/{len(index["files"])} files ready', flush=True)
        for split, expected in COUNTS.items():
            counts[split] = len(list((root / 'dataset/images' / split).glob('*.jpg')))
            if counts[split] != expected:
                raise ValueError(f'{split}: {counts[split]} != {expected}')
        data = {'path': str(root / 'dataset'), 'train': None, 'val': 'images/val', 'test': 'images/test', 'names': NAMES, 'nc': 4}
        (root / 'data.yaml').write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')
        active = []
        known = index['checkpoints']
        for name, spec in known.items():
            folder = cfg['model_paths'].get(name)
            candidates = list(Path(folder).rglob('best.pt')) if folder and Path(folder).exists() else []
            if not candidates:
                candidates = list(search.rglob('best.pt'))
            data = None
            for p in candidates:
                if p.stat().st_size == spec['bytes'] and digest(p) == spec['sha256']:
                    data = p.read_bytes()
                    break
            if data is None and name == 'yolov8x':
                for z in zip_handles:
                    for info in z.infolist():
                        if info.filename.endswith('/best.pt') and info.file_size == spec['bytes']:
                            candidate = z.read(info)
                            if hashlib.sha256(candidate).hexdigest() == spec['sha256']:
                                data = candidate
                                break
                    if data is not None:
                        break
            if data is None:
                if name == 'yolov8x':
                    print('[prepare] YOLOv8x baseline chưa gắn input: chạy hai model YOLO26. Có thể thêm best.pt/ZIP YOLOv8x cũ để so sánh đủ ba.', flush=True)
                    continue
                raise FileNotFoundError(f'{name}: không tìm thấy đúng best.pt đã train trong {folder}. Kiểm tra model input, không dùng resume_checkpoint.pt.')
            target = root / 'models' / name / 'weights/best.pt'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            active.append(name)
        save(root / 'active_models.json', active)
        save(root / 'evidence/input_manifest.json', {k:v for k,v in index.items() if k != 'files'})
        save(root / 'evidence/input_verification.json', {'state': 'verified', 'files': len(index['files']), 'models': active, 'counts': counts,
            'asset_index_sha256': digest(root / 'code/asset_index.json')})
        print('[prepare] Ready:', active, counts, 'NO TRAIN.', flush=True)
    finally:
        for z in zip_handles:
            z.close()


def preflight(root, cfg):
    import torch
    import ultralytics
    import supervision
    import sentencepiece
    import google.protobuf
    from ultralytics import YOLO
    from render_helpers import check_names, gpu_info, open_capture
    if not torch.cuda.is_available():
        raise RuntimeError('Bật GPU T4 trong Kaggle Settings rồi chạy lại. Không tự chuyển sang CPU.')
    for name in MODELS:
        p = root / 'models' / name / 'weights/best.pt'
        m = YOLO(str(p))
        check_names(m.names)
        # Actual forward catches incompatible checkpoints before long evaluation.
        cap = open_capture(root / 'assets' / cfg['videos'][0])
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError('Unreadable demo source')
        m.predict(frame, imgsz=cfg['imgsz'], device=0, quantize=32, nms=True, verbose=False)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        print('[preflight] checkpoint OK:', name, flush=True)
    if cfg['make_videos']:
        if not shutil.which('ffmpeg'):
            raise RuntimeError('ffmpeg missing: install ffmpeg or set MAKE_VIDEOS=False.')
        from transformers import AutoProcessor, SiglipVisionModel
        from team_classifier import SIGLIP_MODEL_PATH, SIGLIP_REVISION
        AutoProcessor.from_pretrained(SIGLIP_MODEL_PATH, revision=SIGLIP_REVISION)
        feature_model = SiglipVisionModel.from_pretrained(SIGLIP_MODEL_PATH, revision=SIGLIP_REVISION)
        del feature_model
    runtime = gpu_info()
    runtime.update({'supervision': supervision.__version__, 'sentencepiece': sentencepiece.__version__, 'protobuf': google.protobuf.__version__})
    save(root / 'evidence/runtime.json', runtime)
    (root / 'evidence/pip_freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True), encoding='utf-8')
    print('[preflight] All three checkpoints and video dependencies ready.', flush=True)


def evaluate(root, cfg, name):
    import torch
    import numpy as np
    from ultralytics import YOLO
    from render_helpers import check_names, gpu_info
    out = root / 'models' / name
    best = out / 'weights/best.pt'
    for split in ['val', 'test']:
        result_file = out / f'{split}_metrics.json'
        if result_file.exists():
            record = read(result_file)
            if record['best_sha256'] == digest(best) and record['config'] == cfg:
                print(f'[{name}] {split} already complete; reused verified result.', flush=True)
                continue
            raise RuntimeError('Existing evaluation config/hash differs: choose a new RUN_NAME')
        print(f'[{name}] {split}: evaluating {COUNTS[split]} images, FP32, batch=1, imgsz={cfg["imgsz"]}', flush=True)
        model = YOLO(str(best))
        check_names(model.names)
        started = time.perf_counter()
        metrics = model.val(data=str(root / 'data.yaml'), split=split, imgsz=cfg['imgsz'],
                            batch=1, device=0, workers=cfg['workers'], quantize=32,
                            conf=0.001, iou=0.7, max_det=300, augment=False, rect=True,
                            nms=True, plots=True, save_json=False, save_txt=True, save_conf=True, project=str(out / 'eval'),
                            name=split, exist_ok=True, verbose=False)
        classes = {}
        for i, class_id in enumerate(metrics.box.ap_class_index):
            classes[NAMES[int(class_id)]] = {'precision': float(metrics.box.p[i]), 'recall': float(metrics.box.r[i]),
                'ap50': float(metrics.box.ap50[i]), 'ap50_95': float(metrics.box.ap[i])}
        save(result_file, {'model': name, 'split': split, 'interpretation': 'validation_game9' if split == 'val' else 'regression_game8_not_blind_final_test',
            'best_sha256': digest(best), 'config': cfg, 'head': 'nms', 'classes': classes,
            'all': {'precision': float(metrics.box.mp), 'recall': float(metrics.box.mr), 'ap50': float(metrics.box.map50), 'ap50_95': float(metrics.box.map)},
            'seconds': time.perf_counter() - started, 'speed_ms': metrics.speed, 'runtime': gpu_info(),
            'confusion_matrix': np.asarray(metrics.confusion_matrix.matrix).tolist(),
            'note': 'P/R are evaluator-selected operating point. No training. Same runtime and evaluation settings for all models.'})
        del metrics, model
        gc.collect()
        torch.cuda.empty_cache()


def benchmark(root, cfg, name):
    import torch
    import numpy as np
    from ultralytics import YOLO
    from render_helpers import open_capture, gpu_info
    model = YOLO(str(root / 'models' / name / 'weights/best.pt'))
    cap = open_capture(root / 'assets' / cfg['videos'][0])
    ok, frame = cap.read()
    if not ok:
        raise ValueError('Benchmark source unreadable')
    args = dict(imgsz=cfg['imgsz'], conf=cfg['ball_conf'], iou=0.7, device=0, quantize=16, nms=True, verbose=False)
    for _ in range(cfg['warmup_frames']):
        model.predict(frame, **args)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(cfg['benchmark_frames']):
        ok, frame = cap.read()
        if not ok:
            break
        torch.cuda.synchronize()
        started = time.perf_counter()
        model.predict(frame, **args)[0].boxes.cpu()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - started) * 1000)
    cap.release()
    if len(samples) != cfg['benchmark_frames']:
        raise ValueError('Benchmark frame count differs')
    save(root / 'models' / name / 'benchmark.json', {'model': name, 'head': 'nms', 'batch': 1, 'quantize': 16,
        'frames': len(samples), 'imgsz': cfg['imgsz'], 'detector_fps': 1000 / float(np.mean(samples)),
        'latency_mean_ms': float(np.mean(samples)), 'latency_p95_ms': float(np.percentile(samples, 95)),
        'peak_allocated_vram_bytes': torch.cuda.max_memory_allocated(), 'latencies_ms': samples, 'runtime': gpu_info(),
        'scope': 'Sequential one GPU. Predict incl preprocessing/postprocessing and output transfer; excludes decode, tracking, teams, drawing, encoding.'})
    del model
    gc.collect()
    torch.cuda.empty_cache()


def report(root, cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    out = root / 'report'
    out.mkdir(exist_ok=True)
    records, rows, speeds = [], [], []
    for name in MODELS:
        for split in ['val', 'test']:
            path = root / 'models' / name / f'{split}_metrics.json'
            if path.exists():
                item = read(path)
                records.append(item)
                for cls, metrics in {'all': item['all'], **item['classes']}.items():
                    rows.append({'model': name, 'split': split, 'class': cls, **metrics})
        p = root / 'models' / name / 'benchmark.json'
        if p.exists():
            speeds.append(read(p))
    with (out / 'metrics.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['model', 'split', 'class', 'precision', 'recall', 'ap50', 'ap50_95'])
        w.writeheader()
        w.writerows(rows)
    save(out / 'summary.json', {'evaluations': records, 'benchmarks': speeds, 'status': read(root / 'status.json') if (root / 'status.json').exists() else {},
         'tracking_metrics': None, 'reason': 'Visual tracking demos only; MOT ground truth included in inputs but IDF1/HOTA not computed in this notebook.'})
    for split in ['val', 'test']:
        entries = [r for r in records if r['split'] == split]
        if not entries:
            continue
        fig, ax = plt.subplots(figsize=(11, 4.5))
        categories = ['all'] + NAMES
        width = .8 / len(entries)
        for i, entry in enumerate(entries):
            values = [entry['all']] + [entry['classes'].get(n, {}) for n in NAMES]
            ax.bar(np.arange(5) - .4 + width * (i + .5), [v.get('ap50_95', 0) * 100 for v in values], width, label=entry['model'])
        ax.set_xticks(np.arange(5), categories)
        ax.set_ylim(0, 100)
        ax.set_ylabel('AP50-95 (%)')
        ax.set_title('SoccerNet: ' + ('validation game 9' if split == 'val' else 'regression game 8 (previously used)'))
        ax.legend()
        for suffix in ['png', 'svg']:
            fig.savefig(out / f'{split}_ap_comparison.{suffix}', bbox_inches='tight')
        plt.close(fig)
    if speeds:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar([r['model'] for r in speeds], [r['detector_fps'] for r in speeds])
        ax.set_ylabel('Detector FPS (not full pipeline FPS)')
        ax.set_title('Same GPU, sequential FP16 batch 1, image 1280')
        fig.savefig(out / 'detector_speed.png', bbox_inches='tight')
        plt.close(fig)
    lines = ['# SoccerNet checkpoint comparison — evaluation only', '',
        'No weights updated. No training or optimizer steps. All three best.pt were fine-tuned on Roboflow v10.',
        'Validation: 1000 images from game 9. Regression: 570 images from previously used game 8; not a blind final test.',
        'Source-match independence from Roboflow v10 has not been established; do not claim an untouched cross-domain benchmark.',
        'Canonical labels: ball, goalkeeper, player, referee. Original SoccerNet IDs remapped 0→2, 1→1, 2→3, 3→0.',
        'Comparison uses the same Ultralytics version, NMS head, FP32, batch 1 and image size. Previous v10 scores concern a different dataset.',
        'SoccerNet clips include tiny/occluded objects and temporal correlation; inspect per-class AP and PR curves, not just all-class mAP.',
        'ByteTrack IDs are within-clip track IDs, not jersey numbers. Yellow ball annotations are detector outputs; missing balls remain missing.',
        'Ground-truth tracking files are bundled, but IDF1/HOTA are not evaluated here.', '',
        '| Model | Split | AP50 | AP50-95 | Player AP50-95 | Ball AP50-95 |', '|---|---|---:|---:|---:|---:|']
    for r in records:
        v = lambda x: f'{x*100:.2f}'
        lines.append(f'| {r["model"]} | {r["split"]} | {v(r["all"]["ap50"])} | {v(r["all"]["ap50_95"])} | {v(r["classes"].get("player", {}).get("ap50_95", 0))} | {v(r["classes"].get("ball", {}).get("ap50_95", 0))} |')
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def package(root, cfg):
    # Explicit whitelist: exclude datasets, downloaded feature model and Python environment.
    paths = [root / 'config.json', root / 'status.json', root / 'data.yaml']
    for folder in ['evidence', 'models', 'report', 'logs', 'code']:
        paths.extend(p for p in (root / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    paths = sorted({p for p in paths if p.is_file() and not p.name.endswith(('.tmp', '.cache')) and '_temporary' not in p.name})
    inventory = [{'path': p.relative_to(root).as_posix(), 'bytes': p.stat().st_size, 'sha256': digest(p)} for p in paths]
    save(root / 'output_manifest.json', inventory)
    output = root.parent / f'{root.name}_results.zip'
    temp = output.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for p in paths + [root / 'output_manifest.json']:
            z.write(p, p.relative_to(root).as_posix())
    temp.replace(output)
    print('RESULT ZIP:', output, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'preflight', 'run', 'export'])
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    cfg = read(root / 'config.json')
    global MODELS
    if (root / 'active_models.json').exists():
        MODELS = read(root / 'active_models.json')
    if args.action == 'prepare':
        prepare_mounted(root, cfg)
    elif args.action == 'preflight':
        preflight(root, cfg)
    elif args.action == 'run':
        statuses = {}
        for name in MODELS:
            statuses[name] = {}
            stages = [('evaluate', evaluate), ('benchmark', benchmark)]
            if cfg['make_videos']:
                from render_helpers import video
                stages.append(('video', video))
            for stage, fn in stages:
                try:
                    fn(root, cfg, name)
                    statuses[name][stage] = 'complete'
                except Exception:
                    error = traceback.format_exc()
                    print(error, flush=True)
                    statuses[name][stage] = {'state': 'failed', 'error': error}
                save(root / 'status.json', statuses)
            gc.collect()
        report(root, cfg)
        failed = any(v != 'complete' for stages in statuses.values() for v in stages.values())
        package(root, cfg)
        if failed:
            raise RuntimeError('Có bước lỗi. Kết quả đã hoàn thành vẫn được đóng ZIP; xem status.json và log. Chạy cell export để lấy file.')
    else:
        report(root, cfg)
        package(root, cfg)


if __name__ == '__main__':
    main()
