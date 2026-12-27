"""Generate a standalone private Kaggle notebook, preserving the user's SDK key."""
from pathlib import Path
import ast
import json
import os
import textwrap
import zipfile

HERE = Path(__file__).resolve().parent
NOTEBOOKS = HERE.parents[1] / "notebooks"
OUT = NOTEBOOKS / "12_yolo26s_yolo26m_parallel_kaggle.ipynb"


def preserved_key():
    for path in [OUT, NOTEBOOKS / "11_roboflow_soccer_reference_reproduction.ipynb"]:
        if not path.exists():
            continue
        for cell in json.loads(path.read_text(encoding="utf-8")).get("cells", []):
            source = cell.get("source", "")
            source = "".join(source) if isinstance(source, list) else source
            if cell.get("cell_type") != "code" or source.startswith("%%"):
                continue
            for statement in ast.parse(source).body:
                if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ROBOFLOW_API_KEY" for t in statement.targets):
                    value = ast.literal_eval(statement.value)
                    if value:
                        return value
    return ""


def baseline():
    destination = HERE / "baseline_yolov8x.json"
    if destination.is_file():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if existing.get("dataset_fingerprint"):
            return destination.read_text(encoding="utf-8")
    evidence_zip = Path(os.environ.get("EVIDENCE_ZIP", "downloads/roboflow_soccer_reference_results.zip"))
    with zipfile.ZipFile(evidence_zip) as archive:
        entries = {split: json.loads(archive.read(f"evidence/eval-trained_{split}_b16_r1_metrics.json")) for split in ["val", "test"]}
        manifest = json.loads(archive.read("evidence/dataset_manifest.json"))
    from round1 import dataset_fingerprint
    result = {"source": evidence_zip.name, "best_sha256": entries['val']['model_sha256'],
              "dataset_fingerprint": dataset_fingerprint(manifest["files"]),
              "runtime": "Ultralytics 8.2.63 / torch 2.3.1+cu121 / eval batch 16", "rounded_cli_metrics": True}
    for split, entry in entries.items():
        result[split] = {"all": entry['metrics']['all'], "classes": {k:v for k,v in entry['metrics'].items() if k != "all"}}
    result = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    destination.write_text(result, encoding="utf-8")
    return result


def build():
    cells = []
    def md(source):
        cells.append(dict(cell_type="markdown", metadata={}, source=textwrap.dedent(source).strip() + "\n"))
    def code(source):
        cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=textwrap.dedent(source).strip() + "\n"))

    md("""
    # Vòng 1: YOLO26s + YOLO26m — train song song trên 2 GPU

    **Kaggle Settings: GPU T4 ×2, Internet ON.** Import notebook này và Run All.
    Hai model chạy độc lập: YOLO26s → GPU vật lý 0, YOLO26m → GPU vật lý 1.
    Chỉ chạy hai model theo yêu cầu; chưa chạy RF-DETR và chưa trộn dataset mới.

    Fine-tune từ pretrained COCO, đúng dataset v10 của vòng YOLOv8x trước.
    Mặc định 50 epoch, ảnh 1280, batch 6/model. Giữ nguyên bản tái lập cũ.
    API key đã được giữ từ notebook riêng trước; giữ notebook này ở chế độ **Private**.

    **Đầu ra:** trọng số best/last + checkpoint resume, sơ đồ/báo cáo/biểu đồ,
    PR/F1/confusion matrices, CSV/JSON/log và **6 video test** (3 ×30 giây/model).
    Video có vòng dưới chân, ID nhỏ trên đầu, màu đội và bóng đánh dấu vàng.
    Cell cuối đóng gói ZIP và thử tải tự động; luôn có link dự phòng.
    """)
    code("""
    from pathlib import Path
    import os, sys, subprocess, json, time, shutil

    RUN_NAME = 'yolo26_round1_v10_seed42'
    ROOT = Path('/kaggle/working') / RUN_NAME
    ROOT.mkdir(parents=True, exist_ok=True)
    ROBOFLOW_API_KEY = __PRIVATE_KEY__
    DATA_INPUT = None  # hoặc đường dẫn folder v10 chứa data.yaml; tự dùng lại dataset cũ nếu còn
    RESUME_INTERRUPTED = True
    EPOCHS = 50
    IMGSZ = 1280
    BATCH_PER_MODEL = 6  # mỗi GPU một model; không phải batch tổng DDP
    VIDEO_SECONDS = 30
    CONFIG = {
        'epochs': EPOCHS, 'imgsz': IMGSZ, 'batch': BATCH_PER_MODEL, 'seed': 42,
        'workers': 2, 'cpu_threads': 2, 'resume_interrupted': RESUME_INTERRUPTED,
        'data_input': str(DATA_INPUT) if DATA_INPUT else None,
        'videos': ['2e57b9_0.mp4', '0bfacc_0.mp4', '08fd33_0.mp4'],
        'video_seconds': VIDEO_SECONDS, 'output_max_width': 1280,
        'evaluate_both_heads': True, 'video_head': 'nms', 'inference_half': True,
        'person_conf': 0.25, 'ball_conf': 0.15,
        'warmup_frames': 10, 'benchmark_frames': 120,
        'calibration_seconds': 15, 'calibration_sample_frames': 12,
        'calibration_max_crops': 300, 'team_refresh_frames': 50,
    }
    config_path = ROOT / 'config.json'
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        # Resume toggle is operational; changing the experiment requires a new run.
        comparable = lambda c: {k:v for k,v in c.items() if k != 'resume_interrupted'}
        if comparable(previous) != comparable(CONFIG):
            raise RuntimeError('Config đã đổi: đặt RUN_NAME mới để bảo toàn kết quả cũ.')
    config_path.write_text(json.dumps(CONFIG, indent=2), encoding='utf-8')
    for folder in ['logs', 'evidence', 'models', 'report']:
        (ROOT / folder).mkdir(exist_ok=True)
    print('Output:', ROOT)
    subprocess.run(['nvidia-smi'], check=True)
    """.replace("__PRIVATE_KEY__", json.dumps(preserved_key())))
    md("""
    ## 1. Môi trường riêng và kiểm tra 2 GPU

    Dùng Python 3.11, Torch 2.6.0 CUDA 12.4 và Ultralytics 8.4.174 cố định.
    Không thay package của notebook kernel hoặc môi trường tái lập YOLOv8x.
    Lần đầu cần tải package/trọng số; các lần sau dùng lại môi trường.
    """)
    code("""
    BOOT = Path('/kaggle/working/yolo26_bootstrap')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--target', str(BOOT), 'uv==0.6.17'], check=True)
    sys.path.insert(0, str(BOOT))
    import uv
    UV = str(uv.find_uv_bin())
    ENV = Path('/kaggle/working/yolo26_py311')
    PY = ENV / 'bin/python'
    CHILD_ENV = os.environ.copy()
    CHILD_ENV.pop('CUDA_VISIBLE_DEVICES', None)
    (ROOT / 'runtime/coordinator').mkdir(parents=True, exist_ok=True)
    CHILD_ENV.update({
        'PYTHONUNBUFFERED': '1', 'MPLBACKEND': 'Agg', 'UV_LINK_MODE': 'copy',
        'WANDB_DISABLED': 'true', 'WANDB_MODE': 'disabled', 'NO_ALBUMENTATIONS_UPDATE': '1',
        'HF_HUB_DISABLE_TELEMETRY': '1', 'TOKENIZERS_PARALLELISM': 'false',
        'USE_TF': '0', 'USE_FLAX': '0',
        'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
        'NUMBA_NUM_THREADS': '2', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
        'YOLO_CONFIG_DIR': str(ROOT / 'runtime/coordinator'),
    })
    if not PY.exists():
        subprocess.run([UV, 'venv', '--python', '3.11', '--seed', str(ENV)], env=CHILD_ENV, check=True)
    subprocess.run([UV, 'pip', 'install', '--python', str(PY),
                    'torch==2.6.0', 'torchvision==0.21.0',
                    '--index-url', 'https://download.pytorch.org/whl/cu124'], env=CHILD_ENV, check=True)
    """)
    code("%%writefile /kaggle/working/yolo26_requirements.txt\n" + (HERE / "requirements.txt").read_text(encoding="utf-8"))
    code("""
    shutil.copy2('/kaggle/working/yolo26_requirements.txt', ROOT / 'requirements.txt')
    subprocess.run([UV, 'pip', 'install', '--python', str(PY), '-r', str(ROOT / 'requirements.txt')], env=CHILD_ENV, check=True)
    preflight = r'''
    import json, torch, ultralytics, supervision, cv2, shutil, os
    import sentencepiece, google.protobuf
    torch.set_num_threads(2)
    assert ultralytics.__version__ == '8.4.174'
    assert torch.__version__.split('+')[0] == '2.6.0'
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, 'Chọn GPU T4 x2 trong Settings.'
    assert shutil.which('ffmpeg'), 'Kaggle cần có ffmpeg để xuất H.264.'
    info = {'torch': torch.__version__, 'ultralytics': ultralytics.__version__,
            'supervision': supervision.__version__, 'opencv': cv2.__version__,
            'sentencepiece': sentencepiece.__version__, 'protobuf': google.protobuf.__version__,
            'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    print(json.dumps(info, indent=2))
    '''
    preflight = __import__('textwrap').dedent(preflight)
    result = subprocess.run([str(PY), '-c', preflight], env=CHILD_ENV, check=True, text=True, capture_output=True)
    print(result.stdout)
    (ROOT / 'evidence/runtime_preflight.txt').write_text(result.stdout, encoding='utf-8')
    """)
    md("""
    ## 2. Runner tự chứa và dữ liệu đã kiểm tra

    Cell dưới ghi runner đầy đủ. API key chỉ truyền cho bước tải dataset,
    không đưa vào config, log, report hoặc ZIP. Không tự gắn bộ SoccerNet cũ.
    """)
    code("RUNNER_SOURCE = " + repr((HERE / "round1.py").read_text(encoding="utf-8")))
    code("""
    (ROOT / 'round1.py').write_text(RUNNER_SOURCE, encoding='utf-8')
    compile(RUNNER_SOURCE, str(ROOT / 'round1.py'), 'exec')
    """)
    code("BASELINE_SOURCE = " + repr(baseline()) + "\n(ROOT / 'baseline_yolov8x.json').write_text(BASELINE_SOURCE, encoding='utf-8')\n"
         + "README_SOURCE = " + repr((HERE / "README.md").read_text(encoding="utf-8")) + "\n(ROOT / 'README.md').write_text(README_SOURCE, encoding='utf-8')")
    code("""
    import threading
    import queue

    def worker_environment(gpu=None, name='coordinator', download=False):
        env = CHILD_ENV.copy()
        env.pop('ROBOFLOW_API_KEY', None)
        config_dir = ROOT / 'runtime' / name
        config_dir.mkdir(parents=True, exist_ok=True)
        env['YOLO_CONFIG_DIR'] = str(config_dir)
        if gpu is not None:
            env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        else:
            env['CUDA_VISIBLE_DEVICES'] = ''  # preparation/report cannot claim training VRAM
        if download and ROBOFLOW_API_KEY:
            env['ROBOFLOW_API_KEY'] = ROBOFLOW_API_KEY
        return env

    def run_stage(stage_name, model=None, gpu=None, download=False, allow_failure=False):
        label = stage_name + ('_' + model if model else '')
        log = ROOT / 'logs' / (label + '.log')
        command = [str(PY), '-u', str(ROOT / 'round1.py'), stage_name, '--root', str(ROOT)]
        if model:
            command += ['--model', model]
        started = time.monotonic()
        with log.open('w', encoding='utf-8') as handle:
            process = subprocess.Popen(command, env=worker_environment(gpu, label, download),
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding='utf-8', errors='replace', bufsize=1)
            try:
                for line in process.stdout:
                    handle.write(line)
                    handle.flush()
                    print(line, end='', flush=True)
                exit_code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
                raise
        status = {'stage': stage_name, 'model': model, 'physical_gpu': gpu,
                  'exit_code': exit_code, 'seconds': time.monotonic() - started}
        (ROOT / 'evidence' / (label + '_status.json')).write_text(json.dumps(status, indent=2), encoding='utf-8')
        if exit_code and not allow_failure:
            raise RuntimeError(f'{label} thất bại. Xem {log}; có thể chạy cell ZIP cuối để lấy log.')
        return exit_code

    run_stage('prepare', download=True)
    """)
    md("""
    ## 3. Train đồng thời — một model trên mỗi GPU

    Tiến trình con bị giới hạn GPU trước khi import Torch: bên trong cả hai đều dùng
    logical `device=0`, nhưng được ánh xạ tới GPU vật lý 0 và 1 khác nhau.
    Tối đa 2 workers đọc dữ liệu/model; không dùng RAM cache.
    Mỗi 20 giây hiện trạng thái, mỗi epoch có JSON tiến độ và log riêng.
    Một model lỗi không tự hủy model còn lại. Ctrl+C dừng cả hai và giữ checkpoint đã ghi.
    Không âm thầm đổi batch hay độ phân giải nếu OOM.
    """)
    code("""
    jobs = {}
    started = time.monotonic()
    try:
        for model_name, physical_gpu in [('yolo26s', 0), ('yolo26m', 1)]:
            log_path = ROOT / 'logs' / f'train_{model_name}.log'
            handle = log_path.open('a', encoding='utf-8')
            handle.write('\\n=== New worker invocation ===\\n')
            handle.flush()
            command = [str(PY), '-u', str(ROOT / 'round1.py'), 'train', '--root', str(ROOT), '--model', model_name]
            process = subprocess.Popen(command, env=worker_environment(physical_gpu, model_name),
                                       stdout=handle, stderr=subprocess.STDOUT)
            jobs[model_name] = {'process': process, 'log': handle, 'gpu': physical_gpu}
            print(f'{model_name} → GPU {physical_gpu}; log: {log_path}', flush=True)
        last_update = -30
        while any(j['process'].poll() is None for j in jobs.values()):
            elapsed = time.monotonic() - started
            if elapsed - last_update >= 20:
                for name, job in jobs.items():
                    progress = ROOT / 'models' / name / 'progress.json'
                    state = json.loads(progress.read_text()) if progress.exists() else {}
                    code = job['process'].poll()
                    epoch = state.get('epoch_completed', state.get('epoch_started', '?'))
                    print(f"[{elapsed/60:.1f} min] {name} | GPU {job['gpu']} | epoch {epoch}/{EPOCHS} | "
                          + ('running' if code is None else f'exit={code}'), flush=True)
                last_update = elapsed
            time.sleep(2)
    except KeyboardInterrupt:
        for job in jobs.values():
            if job['process'].poll() is None:
                job['process'].terminate()
        for job in jobs.values():
            job['process'].wait()
        print('Đã dừng hai worker; giữ checkpoint hiện có. Có thể chạy cell ZIP cuối.', flush=True)
        raise
    finally:
        for job in jobs.values():
            job['log'].close()
    failures = {name: job['process'].returncode for name, job in jobs.items() if job['process'].returncode}
    parallel_status = {'wall_seconds': time.monotonic()-started,
                       'workers': {name: {'physical_gpu': j['gpu'], 'exit_code': j['process'].returncode} for name,j in jobs.items()}}
    (ROOT / 'evidence/parallel_training.json').write_text(json.dumps(parallel_status, indent=2), encoding='utf-8')
    if failures:
        for name in failures:
            print('\\n'.join((ROOT / 'logs' / f'train_{name}.log').read_text(errors='replace').splitlines()[-30:]))
        print(f'Worker lỗi: {failures}. Tiếp tục đánh giá model hoàn tất và xuất ZIP MỘT PHẦN.')
    READY_MODELS = []
    for name in ['yolo26s', 'yolo26m']:
        status_path = ROOT / 'models' / name / 'train_status.json'
        if status_path.exists() and json.loads(status_path.read_text()).get('state') == 'complete':
            READY_MODELS.append(name)
    print(f'Kết thúc train; wall time {parallel_status["wall_seconds"]/60:.1f} phút. Model hoàn tất: {READY_MODELS}')
    """)
    md("""
    ## 4. Đánh giá và đo tốc độ lần lượt

    Val/test cả NMS và head end-to-end; ảnh 1280, batch 1, FP32, có PR/F1 và confusion matrix.
    Benchmark PyTorch FP16 sau 10 frame warm-up, 120 frame đo, CUDA synchronize;
    ghi mean/p50/p95 và VRAM. Đây là tốc độ detector, không phải FPS toàn pipeline.
    Không có model train khác chiếm GPU lúc đo. Chưa benchmark TensorRT ở lượt này.
    """)
    code("""
    STAGE_ERRORS = [(name, 'train', code) for name, code in globals().get('failures', {}).items()]
    for model_name in READY_MODELS:
        for stage_name in ['evaluate', 'benchmark']:
            code = run_stage(stage_name, model=model_name, gpu=0, allow_failure=True)
            if code:
                STAGE_ERRORS.append((model_name, stage_name, code))
    print('Lỗi cần xem:' if STAGE_ERRORS else 'Đánh giá và benchmark hoàn tất.', STAGE_ERRORS)
    """)
    md("""
    ## 5. Sáu video test: vòng dưới chân + ID trên đầu + bóng

    Mỗi model chạy 3 clip ×30 giây, dùng đúng `models/<model>/train/weights/best.pt` vừa train.
    Human conf 0.25, ball conf 0.15. Ball là detection từ chính model, không thêm detector khác.
    Bóng đánh dấu vòng/trỏ vàng; ID là ByteTrack, không phải số áo.

    Phân đội giữ SigLIP→UMAP→KMeans, dùng calibration 15 giây đầu và lưu kết quả theo ID,
    cập nhật mỗi 50 frame để giảm chi phí. Đây là thay đổi lịch inference, không phải tăng độ chính xác best.pt.
    Team trống không tính mean; chưa phân được thì màu xám. Có ảnh preview và CSV detection từng frame.
    Tiến độ hiện mỗi 50 frame. Thời gian calibration/processing/encode được lưu tách biệt.
    """)
    code("""
    for model_name in READY_MODELS:
        code = run_stage('video', model=model_name, gpu=0, allow_failure=True)
        if code:
            STAGE_ERRORS.append((model_name, 'video', code))
    print('Lỗi cần xem:' if STAGE_ERRORS else 'Video hoàn tất.', STAGE_ERRORS)
    """)
    md("""
    ## 6. Báo cáo và preview

    Sơ đồ pipeline, phân bố dataset, training curves, AP từng lớp, độ trễ detector,
    HTML/Markdown/CSV/JSON và mốc YOLOv8x từ ZIP đã nhận.
    Không tự tạo IDF1/HOTA khi chưa có nhãn tracking; không gọi demo là test trận độc lập.
    """)
    code("""
    run_stage('report')
    from IPython.display import display, Image, Video, Markdown, FileLink, HTML, Javascript
    display(Markdown((ROOT / 'report/REPORT.md').read_text(encoding='utf-8')))
    for image in [ROOT / 'report/validation_comparison.png', ROOT / 'report/detector_latency.png']:
        if image.exists():
            display(Image(filename=str(image), width=1000))
    for model_name in ['yolo26s', 'yolo26m']:
        previews = sorted((ROOT / 'models' / model_name / 'videos').glob('*_frame*.jpg'))
        if previews:
            print(model_name)
            display(Image(filename=str(previews[0]), width=1000))
        movies = sorted((ROOT / 'models' / model_name / 'videos').glob('*_ellipse_ball.mp4'))
        if movies:
            display(Video(filename=str(movies[0]), embed=True, width=1000))
    """)
    md("""
    ## 7. Đóng gói và tải ZIP — có thể chạy riêng cell này khi cần tải lại

    Chỉ đóng gói output, **không train hoặc xuất video lại**.
    Gồm best/last, checkpoint periodic mới nhất, đầy đủ biểu đồ/báo cáo/log và video/CSV.
    Kiểm tra CRC trước khi công bố link; kết quả thiếu được đặt tên `PARTIAL_results`.
    Không đưa key, môi trường Python, raw dataset hay cache pretrained vào ZIP.

    Cell thử tự tải bằng trình duyệt. Nếu Kaggle chặn, **bấm link mới ngay dưới cell**.
    Dùng đường dẫn tương đối từ `/kaggle/working` để tránh lỗi link tuyệt đối ở lần trước.
    """)
    code("""
    from IPython.display import display, FileLink, HTML, Javascript
    import uuid
    run_stage('package')
    exported = json.loads((ROOT / 'export_status.json').read_text())
    archive = Path(exported['zip'])
    assert archive.is_file()
    os.chdir('/kaggle/working')
    print('HOÀN TẤT' if exported['complete'] else 'KẾT QUẢ MỘT PHẦN — xem MANIFEST.json và logs')
    print(f"ZIP: {archive.name} | {exported['bytes']/1024**2:.1f} MiB")
    print('SHA256:', exported['sha256'])
    element_id = 'download_' + uuid.uuid4().hex
    link_html = FileLink(archive.name)._repr_html_()
    display(HTML(f'<div id="{element_id}"><b>Bấm tải ZIP nếu chưa tự tải:</b><br>{link_html}</div>'))
    display(Javascript('''(() => {
        const a = document.querySelector('#''' + element_id + ''' a');
        if (a) { a.download = ''' + json.dumps(archive.name) + '''; a.click(); }
    })();'''))
    """)
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"},
                "kaggle": {"accelerator": "gpu", "isInternetEnabled": True, "language": "python", "sourceType": "notebook", "isGpuEnabled": True}},
                "nbformat": 4, "nbformat_minor": 4}
    OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Built {OUT.name}: {len(cells)} cells (private credential preserved, not printed)")


if __name__ == "__main__":
    build()
