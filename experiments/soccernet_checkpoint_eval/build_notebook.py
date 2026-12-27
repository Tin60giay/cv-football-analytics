"""Build one self-contained notebook using already mounted Kaggle inputs."""
from pathlib import Path
import ast
import base64
import hashlib
import json
import textwrap
import zipfile
import zlib

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
OUTPUT = PROJECT / 'notebooks/13_soccernet_checkpoint_evaluation_kaggle.ipynb'
REVISION = '7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed'

CAPTURE = '''
class DirectoryCapture:
    """Read original JPEGs at original frame rate, without source re-encoding."""
    def __init__(self, path):
        import cv2, configparser
        self.path = Path(path)
        ini = configparser.ConfigParser()
        ini.read(self.path / 'seqinfo.ini')
        info = ini['Sequence']
        self.frames = sorted((self.path / info.get('imdir', 'img1')).glob('*' + info.get('imext', '.jpg')))
        self.position = 0
        self.props = {cv2.CAP_PROP_FPS: float(info['framerate']), cv2.CAP_PROP_FRAME_WIDTH: float(info['imwidth']),
                      cv2.CAP_PROP_FRAME_HEIGHT: float(info['imheight']), cv2.CAP_PROP_FRAME_COUNT: len(self.frames)}
        expected = int(info['seqlength'])
        if len(self.frames) != expected:
            raise ValueError(f'Incomplete sequence: {len(self.frames)}/{expected}')
    def read(self):
        import cv2
        if self.position >= len(self.frames):
            return False, None
        frame = cv2.imread(str(self.frames[self.position]))
        self.position += 1
        return frame is not None, frame
    def get(self, key):
        import cv2
        return self.position if key == cv2.CAP_PROP_POS_FRAMES else self.props.get(key, 0)
    def set(self, key, value):
        import cv2
        if key != cv2.CAP_PROP_POS_FRAMES:
            return False
        self.position = max(0, min(len(self.frames), int(value)))
        return True
    def release(self):
        pass

def open_capture(path):
    import cv2
    return DirectoryCapture(path) if Path(path).is_dir() else cv2.VideoCapture(str(path))
'''


def rendering():
    source = (HERE.parent / 'yolo26_round1/round1.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    wanted = ['clean_json', 'save', 'read', 'sha', 'check_names', 'gpu_info', 'player_crops', 'fit_teams', 'render_annotation', 'video']
    parts = ['from __future__ import annotations\nimport csv, gc, hashlib, importlib.metadata, json, math, os, shutil, subprocess, sys, time\nfrom pathlib import Path\nNAMES = ["ball", "goalkeeper", "player", "referee"]\n', CAPTURE]
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            s = ast.get_source_segment(source, node)
            s = s.replace('sys.path.insert(0, str(root / "assets/sports"))', '')
            s = s.replace('from sports.common.team import TeamClassifier', 'from team_classifier import TeamClassifier')
            s = s.replace('cv2.VideoCapture(', 'open_capture(')
            s = s.replace('train/weights/best.pt', 'weights/best.pt')
            s = s.replace('extra = {"nms": False} if cfg["video_head"] == "e2e" else {}', 'extra = {"nms": False} if cfg["video_head"] == "e2e" else {"nms": True}')
            s = s.replace('Same newly trained detector', 'Same existing checkpoint detector')
            s = s.replace('No tracking ground truth available.', 'Ground truth bundled; IDF1/HOTA not computed in this notebook.')
            if node.name == 'sha':
                s = s.replace('digest = hashlib.sha256()', '''if Path(path).is_dir():
        values = [(p.relative_to(path).as_posix(), sha(p)) for p in sorted(Path(path).rglob('*')) if p.is_file()]
        return hashlib.sha256(json.dumps(values, separators=(',', ':')).encode()).hexdigest()
    digest = hashlib.sha256()''')
            parts.append(s)
    result = '\n\n'.join(parts) + '\n'
    ast.parse(result)
    (HERE / 'render_helpers.py').write_text(result, encoding='utf-8')
    team = (PROJECT / 'reproductions/roboflow_soccer/upstream/sports/common/team.py').read_text(encoding='utf-8')
    team = team.replace("SIGLIP_MODEL_PATH = 'google/siglip-base-patch16-224'", "SIGLIP_MODEL_PATH = 'google/siglip-base-patch16-224'\nSIGLIP_REVISION = '" + REVISION + "'")
    team = team.replace('SIGLIP_MODEL_PATH).to(device)', 'SIGLIP_MODEL_PATH, revision=SIGLIP_REVISION).to(device)')
    team = team.replace('AutoProcessor.from_pretrained(SIGLIP_MODEL_PATH)', 'AutoProcessor.from_pretrained(SIGLIP_MODEL_PATH, revision=SIGLIP_REVISION)')
    (HERE / 'team_classifier.py').write_text(team, encoding='utf-8')
    license_path = PROJECT / 'reproductions/roboflow_soccer/upstream/LICENSE'
    if license_path.exists():
        (HERE / 'SPORTS_LICENSE').write_bytes(license_path.read_bytes())


def index():
    dataset = PROJECT / 'datasets/soccernet_/c8855698dee5'
    rows = []
    def add(path, data, source=None):
        row = {'path': path, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        if source:
            row['source'] = source
        else:
            row['embedded'] = base64.b64encode(data).decode()
        rows.append(row)
    remap = {0: 2, 1: 1, 2: 3, 3: 0}
    counts = {}
    for split in ['val', 'test']:
        counts[split] = {}
        for image in sorted((dataset / 'images' / split).glob('*.jpg')):
            seq, frame = image.stem.split('_')
            add(f'dataset/images/{split}/{image.name}', image.read_bytes(), f'{seq}/img1/{frame}.jpg')
            label = dataset / 'labels' / split / (image.stem + '.txt')
            lines = []
            for line in label.read_text().splitlines():
                if not line.strip():
                    continue
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(label)
                new = remap[int(fields[0])]
                fields[0] = str(new)
                lines.append(' '.join(fields))
                counts[split][str(new)] = counts[split].get(str(new), 0) + 1
            add(f'dataset/labels/{split}/{label.name}', ('\n'.join(lines) + '\n').encode())
    with zipfile.ZipFile(PROJECT / 'colab_upload/cvfootball_colab_data_v1.zip') as z:
        for name in z.namelist():
            if not name.startswith('demo/') or name.endswith('/'):
                continue
            seq = name.split('/')[1]
            if seq not in ['SNMOT-136', 'SNMOT-139', 'SNMOT-145']:
                continue
            rel = '/'.join(name.split('/')[2:])
            add('assets/' + seq + '/' + rel, z.read(name), seq + '/' + rel if rel.endswith('.jpg') else None)
    specs = {
        'yolov8x': {'bytes': 136787699, 'sha256': '3ff57ba2a1315d6b5e728010f353ca991563500050a48440c20f6b548e2303f5'},
        'yolo26s': {'bytes': 20379070, 'sha256': '3fc5d2663f909ce57fb33c09ea89954fa85fcfb60cd588a3647b204d84022be1'},
        'yolo26m': {'bytes': 44093714, 'sha256': 'f0d54e5e6a8482adf014b740638c36a5a06aeb68e4c7a78c146e9ff609d3cd84'},
    }
    result = {'names': ['ball', 'goalkeeper', 'player', 'referee'], 'counts': {'val': 1000, 'test': 570},
        'instances': counts, 'label_remap': remap, 'validation_game': '9', 'regression_game': '8',
        'regression_note': 'Previously used regression set; not an untouched final test. Roboflow source-match independence unverified.',
        'checkpoints': specs, 'files': rows}
    (HERE / 'asset_index.json').write_text(json.dumps(result, separators=(',', ':')), encoding='utf-8')
    print('Index:', len(rows), 'files', flush=True)


def build():
    rendering()
    if not (HERE / 'asset_index.json').exists():
        index()
    requirements = (HERE.parent / 'yolo26_round1/requirements.txt').read_text()
    requirements = '\n'.join(line for line in requirements.splitlines() if not line.startswith(('roboflow', 'gdown'))) + '\n'
    (HERE / 'requirements.txt').write_text(requirements)
    names = ['evaluate.py', 'render_helpers.py', 'team_classifier.py', 'asset_index.json', 'requirements.txt', 'SPORTS_LICENSE']
    payload = {name: base64.b64encode(zlib.compress((HERE / name).read_bytes(), 9)).decode() for name in names if (HERE / name).exists()}
    cells = []
    def md(s):
        cells.append(dict(cell_type='markdown', metadata={}, source=textwrap.dedent(s).strip() + '\n'))
    def code(s):
        cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=textwrap.dedent(s).strip() + '\n'))
    md('''
    # Đánh giá checkpoint trên SoccerNet — KHÔNG TRAIN

    **Settings: GPU T4, Internet ON.** Giữ hai Model Inputs và dataset **CVFB SoccerNet Tracking** đã gắn, rồi **Run All**.
    Không cần Roboflow/API key và không tải lại SoccerNet từ Internet.

    `best.pt` → đánh giá 1.000 ảnh validation (game 9) + 570 ảnh regression (game 8), benchmark, video.
    Game 8 đã được dùng trước; không gọi đây là test cuối chưa từng đụng tới.
    Notebook tự đọc SoccerNet dạng `train.zip`/`test.zip` hoặc thư mục `SNMOT-*/img1` đã giải nén.
    Nhãn đã đổi đúng ID về `ball, goalkeeper, player, referee`; kiểm tra SHA256 từng ảnh và trọng số.

    Mặc định chạy **YOLO26s + YOLO26m** với các đường dẫn bạn cung cấp.
    Nếu gắn thêm `best.pt` YOLOv8x cũ hoặc ZIP chứa nó, notebook tự nhận đúng SHA256 và so sánh đủ ba model.
    Các model chạy tuần tự trên GPU 0 để số đo tốc độ ít bị ảnh hưởng bởi GPU chạy đồng thời.

    Kết quả gồm AP50/AP50-95 từng lớp, precision/recall, PR/F1/confusion matrices, biểu đồ so sánh,
    trọng số, log, CSV và **3 video ×30 giây/model**: vòng dưới chân, ID trên đầu, màu đội, bóng màu vàng.
    Không tính IDF1/HOTA ở lượt này. Cell cuối có link ZIP và thử tải tự động.
    ''')
    code('''
    from pathlib import Path
    import os, sys, json, subprocess, shutil, time
    RUN_NAME = 'soccernet_checkpoint_eval_v1'
    ROOT = Path('/kaggle/working') / RUN_NAME
    MAKE_VIDEOS = True
    VIDEO_SECONDS = 30  # muốn kiểm tra nhanh trước thì đổi thành 5
    CONFIG = {
        'input_root': '/kaggle/input',
        'model_paths': {
            'yolo26m': '/kaggle/input/models/tun1kit/yolo26m-fuutbull/pytorch/default/1',
            'yolo26s': '/kaggle/input/models/tun1kit/yolo26s-fuutbull/pytorch/default/1',
            'yolov8x': None,  # tự tìm best.pt/ZIP cũ nếu đã gắn vào Input
        },
        'imgsz': 1280, 'workers': 2, 'seed': 42, 'evaluation_protocol_version': 1,
        'make_videos': MAKE_VIDEOS, 'video_seconds': VIDEO_SECONDS,
        'videos': ['SNMOT-136', 'SNMOT-139', 'SNMOT-145'],
        'output_max_width': 1280, 'video_head': 'nms', 'inference_half': True,
        'person_conf': .25, 'ball_conf': .15,
        'warmup_frames': 10, 'benchmark_frames': 120,
        'calibration_seconds': 15, 'calibration_sample_frames': 12,
        'calibration_max_crops': 300, 'team_refresh_frames': 50,
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    for folder in ['code', 'logs', 'models', 'report', 'evidence', 'runtime/coordinator']:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    p = ROOT / 'config.json'
    if p.exists() and json.loads(p.read_text()) != CONFIG:
        raise RuntimeError('Config đã đổi: đổi RUN_NAME để giữ nguyên kết quả cũ.')
    p.write_text(json.dumps(CONFIG, indent=2), encoding='utf-8')
    print('Output:', ROOT)
    subprocess.run(['nvidia-smi'], check=True)
    ''')
    code('import base64, zlib, hashlib\nPAYLOAD = ' + repr(payload) + '''
for name, encoded in PAYLOAD.items():
    (ROOT / 'code' / name).write_bytes(zlib.decompress(base64.b64decode(encoded)))
print('Runner, renderer, nhãn và chỉ mục SHA256 đã sẵn sàng.')
''')
    md('''
    ## Môi trường và kiểm tra đầu vào

    Python 3.11 riêng, Torch 2.6.0 CUDA 12.4, Ultralytics 8.4.174 cố định.
    Cell cài đặt có thể mất vài phút. Không thay package của notebook kernel.
    Chuẩn bị ảnh dùng dataset đã gắn; SigLIP phân màu đội cần tải một lần khi Internet bật.
    ''')
    code('''
    BOOT = Path('/kaggle/working/soccernet_eval_bootstrap')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--target', str(BOOT), 'uv==0.6.17'], check=True)
    sys.path.insert(0, str(BOOT))
    import uv
    UV = str(uv.find_uv_bin())
    ENV = Path('/kaggle/working/soccernet_eval_py311')
    PY = ENV / 'bin/python'
    CHILD_ENV = os.environ.copy()
    CHILD_ENV.update({
        'CUDA_VISIBLE_DEVICES': '0', 'PYTHONUNBUFFERED': '1', 'MPLBACKEND': 'Agg',
        'UV_LINK_MODE': 'copy', 'WANDB_DISABLED': 'true', 'WANDB_MODE': 'disabled',
        'HF_HUB_DISABLE_TELEMETRY': '1', 'TOKENIZERS_PARALLELISM': 'false',
        'USE_TF': '0', 'USE_FLAX': '0', 'NO_ALBUMENTATIONS_UPDATE': '1',
        'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
        'NUMBA_NUM_THREADS': '2', 'YOLO_CONFIG_DIR': str(ROOT / 'runtime/coordinator'),
    })
    if not PY.exists():
        subprocess.run([UV, 'venv', '--python', '3.11', '--seed', str(ENV)], env=CHILD_ENV, check=True)
    subprocess.run([UV, 'pip', 'install', '--python', str(PY), 'torch==2.6.0', 'torchvision==0.21.0',
                    '--index-url', 'https://download.pytorch.org/whl/cu124'], env=CHILD_ENV, check=True)
    subprocess.run([UV, 'pip', 'install', '--python', str(PY), '-r', str(ROOT / 'code/requirements.txt')], env=CHILD_ENV, check=True)

    def run_stage(action):
        log = ROOT / 'logs' / (action + '.log')
        command = [str(PY), '-u', str(ROOT / 'code/evaluate.py'), action, '--root', str(ROOT)]
        print('Running:', action, flush=True)
        with log.open('a', encoding='utf-8') as handle:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1, env=CHILD_ENV, cwd=str(ROOT))
            try:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    handle.write(line)
                    handle.flush()
                returncode = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                raise
        if returncode:
            raise RuntimeError(f'{action} failed, exit={returncode}. Xem dòng lỗi phía trên và {log}.')
    run_stage('prepare')
    run_stage('preflight')
    ''')
    md('''
    ## Đánh giá và xuất video

    **Không có epoch, không gọi train, không sửa trọng số.** FP32 batch 1 để đo AP; FP16 để đo tốc độ/video.
    YOLO26 dùng nhánh NMS giống lượt trước. Chạy đủ hai split trước khi benchmark và dựng video từng model.
    Log in liên tục; đã xong split nào thì giữ lại để chạy tiếp khi cell bị ngắt.
    Nếu một bước lỗi, các kết quả khác vẫn được giữ và đóng ZIP; xem `status.json` để biết phần chưa xong.
    ''')
    code("run_stage('run')")
    md('''
    ## Báo cáo và tải về

    ZIP chứa trọng số, biểu đồ, PR/F1/confusion matrices, báo cáo, CSV/JSON/log và video đã hoàn thành.
    Notebook thử kích hoạt tải tự động; nếu trình duyệt chặn, bấm link ZIP hoặc tải trong Output.
    Để giữ file sau khi tắt session, dùng **Save Version → Quick Save** với tùy chọn lưu output hiện tại nếu giao diện cung cấp.
    ''')
    code('''
    from IPython.display import display, FileLink, Markdown, Image, Video, Javascript
    run_stage('export')
    archive = ROOT.parent / (ROOT.name + '_results.zip')
    report_path = ROOT / 'report/REPORT.md'
    if report_path.exists():
        display(Markdown(report_path.read_text(encoding='utf-8')))
    status_path = ROOT / 'status.json'
    if status_path.exists():
        print('Trạng thái:', status_path.read_text())
    for figure in sorted((ROOT / 'report').glob('*.png')):
        display(Image(filename=str(figure)))
    link = os.path.relpath(archive, Path.cwd()).replace(os.sep, '/')
    print(f'ZIP: {archive} ({archive.stat().st_size / 1024**2:.1f} MiB)')
    display(FileLink(link))
    for video in sorted((ROOT / 'models').glob('*/videos/*.mp4')):
        display(FileLink(os.path.relpath(video, Path.cwd()).replace(os.sep, '/')))
    display(Javascript("const a=document.createElement('a');a.href=" + json.dumps(link) + ";a.download=" + json.dumps(archive.name) + ";document.body.appendChild(a);a.click();a.remove();"))
    ''')
    metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                'language_info': {'name': 'python', 'version': '3.11.0'}}
    notebook = {'cells': cells, 'metadata': metadata, 'nbformat': 4, 'nbformat_minor': 4}
    for cell in cells:
        if cell['cell_type'] == 'code':
            ast.parse(cell['source'])
    OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
    print('Notebook:', OUTPUT, OUTPUT.stat().st_size, flush=True)


if __name__ == '__main__':
    build()
