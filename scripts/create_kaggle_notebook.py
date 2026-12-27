"""Build a staged Kaggle teaching notebook and an optional single-cell export."""
from pathlib import Path
import ast
import base64
import io
import json
import zipfile

PROJECT=Path(__file__).resolve().parents[1]
DEST=PROJECT/'kaggle'
DEST.mkdir(exist_ok=True)

original=(PROJECT/'src/cvfootball/data.py').read_text(encoding='utf-8')
header=original[:original.index('class SoccerData:')]
header=header.replace('NAMES = ["player", "goalkeeper", "referee", "ball"]',
    '# Detector giữ 4 vai trò; tracker ghép nhóm người chung và lưu lại vai trò.\nNAMES = ["player", "goalkeeper", "referee", "ball"]')
methods=original[original.index('    @staticmethod',original.index('class SoccerData:')):original.index('\ndef prepare_dataset')]
methods=methods.replace('            g["team"] =',
    '''            # source_role chỉ phục vụ kiểm tra nhãn GT; không dùng nó để suy luận đội trong inference.
            g["source_role"] = g["cls"]
            g["team"] =''',1)
directory_class='''class DirectoryArchive:
    def __init__(self, folder):
        self.filename=str(folder)
    def read(self, name):
        return (Path(self.filename)/name).read_bytes()
    def close(self):
        pass


class SoccerData:
    def __init__(self, root):
        self.root=Path(root)
        paths=json.loads((self.root/'input_paths.json').read_text(encoding='utf-8'))
        self.archives={};self.clips={};self._gt={};self.fingerprints={}
        for split in ('train','test'):
            folder=Path(paths[split])
            if not folder.is_dir():
                raise FileNotFoundError(f'{folder}: wait for Kaggle Input download to finish and check the provided path')
            self.archives[split]=DirectoryArchive(folder)
            infos=sorted(folder.glob('*/seqinfo.ini'))
            if not infos:
                raise RuntimeError(f'No SNMOT sequence metadata in {folder}; inspect the attached dataset')
            fingerprint=hashlib.sha256()
            for path in infos:
                seq=path.parent.name
                if seq in self.clips:
                    raise RuntimeError(f'Duplicate sequence across train/test roots: {seq}')
                si=self._ini(path.read_bytes())
                gamefile=path.parent/'gameinfo.ini';gtfile=path.parent/'gt/gt.txt'
                gi=self._ini(gamefile.read_bytes())
                for metadata in (path,gamefile,gtfile):
                    fingerprint.update(metadata.relative_to(folder).as_posix().encode())
                    fingerprint.update(metadata.read_bytes())
                self.clips[seq]=dict(split=split,prefix=seq+'/',info=si,game=str(gi['gameid']),gameinfo=gi)
            self.fingerprints[split]=dict(kind='extracted_directory',path=str(folder),
                                          sequences=len(infos),metadata_sha256=fingerprint.hexdigest())

'''
prepare=original[original.index('def prepare_dataset'):]
archive_spec='''archives={s: dict(path=str(Path(z.filename).resolve()), size=Path(z.filename).stat().st_size,
                                  mtime_ns=Path(z.filename).stat().st_mtime_ns) for s, z in data.archives.items()}'''
assert archive_spec in prepare
prepare=prepare.replace(archive_spec,'archives=data.fingerprints')
prepare=prepare.replace('assert train | val | test <= present',
    '''if not train | val | test <= present:
        raise RuntimeError(f'Required game IDs missing: {(train | val | test)-present}. '
                           f'Available game IDs: {sorted(present)}. Set split explicitly; no automatic substitution.')
    for seq,meta in data.clips.items():
        if meta['game'] in train | val and meta['split']!='train':
            raise RuntimeError(f'{seq} belongs to the test input; cannot use it for training/validation')
        if meta['game'] in test and meta['split']!='test':
            raise RuntimeError(f'{seq} regression input is not in the specified test directory')''')
prepare=prepare.replace('source = root / "data/SoccerNet/tracking" / m["split"] / m["prefix"] / "img1" / f"{frame+1:06d}.jpg"',
    '''source = Path(data.archives[m["split"]].filename) / m["prefix"] / m["info"].get("imdir", "img1") / f"{frame+1:06d}{m['info'].get('imext', '.jpg')}"''')
# Kaggle inputs are read-only: symlink images; labels are writable in the mirrored YOLO layout.
prepare=prepare.replace('os.link(source, ip)','os.symlink(source.resolve(), ip)')
prepare=prepare.replace('with ThreadPoolExecutor(max_workers=8)','with ThreadPoolExecutor(max_workers=4)')
prepare=prepare.replace('data = SoccerData(root)','''data = SoccerData(root)
    for seq in config['demo_clips']:
        if seq not in data.clips:
            raise RuntimeError(f'Demo {seq} missing from attached inputs; check download or set demo_clips explicitly')
        meta=data.clips[seq]
        count=min(config['demo_frames'],int(meta['info']['seqlength']))
        folder=Path(data.archives[meta['split']].filename)/meta['prefix']/meta['info'].get('imdir','img1')
        ext=meta['info'].get('imext','.jpg')
        missing=[f'{f:06d}{ext}' for f in range(1,count+1) if not (folder/f'{f:06d}{ext}').is_file()]
        if missing:
            raise RuntimeError(f'{seq} has missing Input images, e.g. {missing[:3]}; wait for download to finish')''')
prepare=prepare.replace('jobs.append((seq, frame, idir / (name + ".jpg"), ldir / (name + ".txt"), "\\n".join(lines)))',
    '''source_image=Path(data.archives[meta['split']].filename)/meta['prefix']/meta['info'].get('imdir','img1')/f"{frame+1:06d}{meta['info'].get('imext','.jpg')}"
                if not source_image.is_file():
                    raise RuntimeError(f'Missing input image {source_image}; wait for Input download to complete')
                jobs.append((seq, frame, idir / (name + ".jpg"), ldir / (name + ".txt"), "\\n".join(lines)))''')
data_source=header+directory_class+methods+'\n'+prepare
experiment=(PROJECT/'src/cvfootball/experiment.py').read_text(encoding='utf-8')
experiment=experiment.replace('select the CV Football GPT kernel instead of CPU Python','enable GPU in Kaggle Settings > Accelerator')
experiment=experiment.replace('# Kết quả local CV Football','# Kết quả Kaggle CV Football')
# Use the explicit last-30-minute callback rather than native last-N-epoch closure.
experiment=experiment.replace('close_mosaic=0 if smoke else 10','close_mosaic=0')
experiment=experiment.replace('from .data import NAMES, SoccerData, atomic_json, prepare_dataset, sha256',
    'from .data import NAMES, SoccerData, atomic_json, prepare_dataset, sha256\nfrom .monitoring import TrainingMonitor, build_data_preview, build_demo_preview, emit, early_stop_due')
experiment=experiment.replace('epochs=1 if smoke else 300, patience=0,',
    'epochs=1 if smoke else 300, patience=0 if smoke else config.get("early_stop_patience",20),')
experiment=experiment.replace('if trainer.epoch+1 < trainer.epochs:\n                    trainer.stop = False  # patience=0; preserve time/user stops below.',
    'if trainer.epoch+1 < trainer.epochs and not early_stop_due(trainer):\n                    trainer.stop = False  # Preserve native early stopping when correcting resume epoch offset.')
callback_anchor='        model.add_callback("on_fit_epoch_end", fit_end)'
experiment=experiment.replace(callback_anchor,callback_anchor+'''
        # The monitoring callbacks keep the UI truthful and export best snapshots after save.
        monitor=TrainingMonitor(config,self.run,smoke)
        for event,callback in [("on_train_start",monitor.start),("on_train_epoch_start",monitor.epoch_start),
                               ("on_train_batch_end",monitor.batch_end),("on_model_save",monitor.model_save),
                               ("on_fit_epoch_end",monitor.fit_end),("on_train_end",monitor.end)]:
            model.add_callback(event,callback)''')
experiment=experiment.replace('            self.update(data_yaml=str(yaml),counts=manifest["counts"])',
    '''            self.update(data_yaml=str(yaml),counts=manifest["counts"])
            if self.config.get('show_previews',True):
                build_data_preview(self.config,manifest,self.run)''')
experiment=experiment.replace('                result["model"]="new_local"',
    '''                if not demo_limit and self.config.get('show_previews',True):
                    try:build_demo_preview(data,seq,output/f"{seq}_ellipse.mp4",output,self.config.get('preview_frames',[0,254,500,651]))
                    except Exception as error:emit('notice',message=f'Video đã lưu; keyframe preview lỗi: {error}')
                result["model"]="new_kaggle"''')
# Kaggle DDP uses explicit torchrun so callbacks are constructed in each rank.
# Parent retains the run lock and performs evaluation exactly once after both ranks exit.
experiment=experiment.replace('class Experiment:',
    'from .distributed import primary_rank, primary_only, devices, launch_training, sync_start, broadcast_value, sync_scheduler\n\n\nclass Experiment:')
experiment=experiment.replace('    def update(self, **kwargs):',
    '    @primary_only\n    def update(self, **kwargs):')
experiment=experiment.replace('        config = self.config\n        name =', '''        config = self.config
        if len(devices(config)) > 1 and 'LOCAL_RANK' not in os.environ:
            return launch_training(self, data_yaml, batch, smoke)
        name =''')
experiment=experiment.replace('            clock["started"] = time.time()',
    '''            sync_start(self, clock, smoke)
            trainer.train_time_start = clock["started"]
            if not smoke:
                trainer.args.time = max(.00001, (self.deadline-clock["started"])/3600)''')
experiment=experiment.replace('            if not clock["clean"] and remaining <= config["clean_final_minutes"]*60:',
    '            if broadcast_value(not clock["clean"] and remaining <= config["clean_final_minutes"]*60):')
experiment=experiment.replace('        def batch_end(trainer):',
    '        @primary_only\n        def batch_end(trainer):')
experiment=experiment.replace('        def fit_end(trainer):',
    '        @primary_only\n        def fit_end(trainer):')
experiment=experiment.replace('        kwargs = dict(data=', '''        # Keep scheduler/epoch caps identical after rank-0 resume correction.
        if 'LOCAL_RANK' in os.environ:
            model.add_callback("on_fit_epoch_end", sync_scheduler)
        kwargs = dict(data=''')
experiment=experiment.replace('name=name, exist_ok=resume,','name=name, exist_ok=True,')
experiment=experiment.replace('        model.train(**kwargs)\n        actual =', '''        model.train(**kwargs)
        if not primary_rank():
            del model
            torch.cuda.empty_cache()
            return None, None
        actual =''')
experiment=experiment.replace('                atomic_json(self.run / "training_summary.json", summary)',
    '                if primary_rank(): atomic_json(self.run / "training_summary.json", summary)')
# Predict/render on one GPU, with an inference batch independent of DDP total batch.
experiment=experiment.replace('    def post_evaluate(self, best, data_yaml, manifest, demo_limit=None):', '''    def post_evaluate(self, best, data_yaml, manifest, demo_limit=None):
        saved_config = self.config
        self.config = dict(saved_config, device=saved_config.get('eval_device',0),
                           batch=saved_config.get('eval_batch',4))
        try:
            return self._post_evaluate_single(best, data_yaml, manifest, demo_limit)
        finally:
            self.config = saved_config

    def _post_evaluate_single(self, best, data_yaml, manifest, demo_limit=None):''')
experiment=experiment.replace('gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,',
    'gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,\n                    train_devices=devices(self.config), gpu_count=torch.cuda.device_count(),')
experiment=experiment.replace('batch=summary["batch"],imgsz=self.config["imgsz"]))',
    'batch=summary["batch"],imgsz=self.config["imgsz"],devices=devices(self.config),ddp=len(devices(self.config))>1))')
experiment=experiment.replace('yaml,manifest=prepare_dataset(self.config)\n                atomic_json(self.run/"dataset_manifest.json",manifest)',
    'yaml,manifest=prepare_dataset(self.config,smoke=self.config.get("smoke_only",False))\n                atomic_json(self.run/"dataset_manifest.json",manifest)')
pipeline=(PROJECT/'src/cvfootball/pipeline.py').read_text(encoding='utf-8')
pipeline=pipeline.replace('def jersey_feature(','''def split_detections(boxes):
    """Tách bóng theo class name: ID bóng đổi khi số lớp đổi, không hardcode 3."""
    boxes=np.asarray(boxes)
    ball_id=NAMES.index("ball")
    return boxes[boxes[:,5]!=ball_id].copy(),boxes[boxes[:,5]==ball_id].copy()


def jersey_feature(''',1)
pipeline=pipeline.replace('people=boxes[boxes[:,5]!=3]','people,_=split_detections(boxes)',1)
pipeline=pipeline.replace('boxes=byframe[f];people=boxes[boxes[:,5]!=3].copy()',
    'boxes=byframe[f];people,ball_candidates=split_detections(boxes)')
pipeline=pipeline.replace('boxes[boxes[:,5]==3],thresholds["ball"]','ball_candidates,thresholds["ball"]')
pipeline=pipeline.replace('np.zeros(3)','np.zeros(NAMES.index("ball"))')
guides={
    'def iou(': '# IoU đo mức chồng lấp giữa hai box (0..1); dùng để ghép prediction với GT.\n',
    'def greedy_hits(': '# Ghép theo confidence giảm dần; mỗi GT chỉ nhận một detection để box trùng không được tính hai TP.\n',
    'def threshold_report(': '# Quét ngưỡng confidence trên VAL, chọn F1 cao nhất từng lớp; không dùng regression để chọn ngưỡng.\n# Ngưỡng này dùng báo cáo và lọc bóng; tracker có gate high/low riêng trong YAML.\n',
    'def raw_split(': '# Lưu detection trước tracker, vì tracker có thể loại box; GT vẫn gồm frame không có detection.\n',
    'def jersey_feature(': '# Cắt thân áo; bỏ crop bị người khác che >25% hoặc quá nhòe; loại pixel cỏ theo HSV.\n# Đặc trưng màu: median + mean Lab (6 số), giúp giảm ảnh hưởng nền xanh và nhiễu màu.\n',
    'class TeamEstimator:': '# K-Means cần >=20 crop sạch. Dự đoán đội tích lũy theo track, không đổi nhãn theo một crop đơn lẻ.\n# Ít hơn 3 phiếu hoặc độ chắc chắn <0.7 => team=-1 (chưa biết), không ép vào A/B.\n',
    'class BallTrajectory:': '# Ưu tiên detection hợp lý theo confidence/khoảng cách. Khi mất bóng chỉ dự đoán tối đa 5 frame.\n# observed/predicted/missing được lưu riêng: predicted không được coi là model đã nhìn thấy bóng.\n',
    'def draw_overlay(': '# Elip chỉ là cách vẽ dễ nhìn; các box/tọa độ vẫn cần cho tracking và đánh giá. Số hiển thị là track ID.\n',
    'def tracking_metrics(': '# IDF1/IDSW/MOTA gồm player+goalkeeper, IoU>=0.5; vai trò goalkeeper vẫn giữ riêng.\n# Độ đúng đội hiện đo trên player sân; thủ môn chưa có module gán đội riêng, không tính giả như đã biết đội.\n',
    'def demo_clip(': '# OFFLINE hai lượt: detect mọi frame + lấy crop áo sạch, rồi ghép track/vẽ video. Chưa phải realtime.\n# GMC hỗ trợ ghép track khi camera lia; chưa chuyển tọa độ pixel sang mét hay tính tốc độ thật.\n# ReID đang tắt. Cầu thủ che khuất lâu vẫn có thể đổi ID; không hứa tracker luôn phục hồi được.\n'
}
for anchor,comment in guides.items():
    assert anchor in pipeline
    pipeline=pipeline.replace(anchor,comment+anchor,1)
modules={'cvfootball/__init__.py':'', 'cvfootball/data.py':data_source,
         'cvfootball/experiment.py':experiment,'cvfootball/pipeline.py':pipeline}
modules['cvfootball/monitoring.py']=(DEST/'monitoring.py').read_text(encoding='utf-8')
modules['cvfootball/distributed.py']=(DEST/'distributed.py').read_text(encoding='utf-8')
for name,source in modules.items():
    ast.parse(source,filename=name)
    target=DEST/'src'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(source,encoding='utf-8')
runner=(PROJECT/'kaggle/runner.py').read_text(encoding='utf-8')
ast.parse(runner)
modules['runner.py']=runner
modules['notebook_ui.py']=(DEST/'notebook_ui.py').read_text(encoding='utf-8')
modules['botsort_local.yaml']=(PROJECT/'configs/botsort_local.yaml').read_text(encoding='utf-8')
template=(PROJECT/'kaggle/cell_template.py').read_text(encoding='utf-8')
template=template.replace('# RUNTIME_BOOTSTRAP_HELPER',(DEST/'runtime_bootstrap.py').read_text(encoding='utf-8'))
# Include readable, commented source instead of opaque compressed/base85 payload.
# Normal triple-quoted literals preserve newlines; escaping only protects the outer literal.
entries=[]
for name,source in sorted(modules.items()):
    escaped=source.replace('\\','\\\\').replace("'''","\\'\\'\\'")
    entries.append(repr(name)+": '''"+escaped+"'''")
file_sources='FILE_SOURCES = {\n'+',\n\n'.join(entries)+'\n}'
cell=template.replace('FILE_SOURCES = {}',file_sources)
ast.parse(cell)
(DEST/'kaggle_train_4h_one_cell.py').write_text(cell,encoding='utf-8')
from kaggle_notebook_layout import build_cells
notebook=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'name':'python3','display_name':'Python 3'},
    'language_info':{'name':'python'},'kaggle':{'isGpuEnabled':True,'isInternetEnabled':True,'language':'python'}},
    cells=build_cells(template,modules))
target=PROJECT/'notebooks/03_kaggle_train_4h.ipynb'
target.write_text(json.dumps(notebook,ensure_ascii=False,indent=2),encoding='utf-8')
(PROJECT/'notebooks/03_kaggle_train_4h_2gpu_v4.ipynb').write_text(json.dumps(notebook,ensure_ascii=False,indent=2),encoding='utf-8')
# Quota-limited variant: no path from Run All into the four-hour main training.
import copy
smoke_notebook=copy.deepcopy(notebook)
for notebook_cell in smoke_notebook['cells']:
    content=''.join(notebook_cell['source'])
    if notebook_cell['id']=='config':
        content=content.replace('SMOKE_ONLY = False','SMOKE_ONLY = True')
        content=content.replace('kaggle_yolo11s_1280_4h_4roles_2gpu_v5','kaggle_yolo11s_1280_4roles_2gpu_smoke_v1')
    if notebook_cell['id']=='overview':
        content='# SMOKE TEST 2 GPU — chỉ 1 epoch nhỏ, không chạy main 4 giờ\n\n'+content
    notebook_cell['source']=content.splitlines(keepends=True)
(PROJECT/'notebooks/04_kaggle_smoke_2gpu.ipynb').write_text(json.dumps(smoke_notebook,ensure_ascii=False,indent=2),encoding='utf-8')
# Recovery artifact reuses trained weights/runtime; it has no training invocation.
recovery=copy.deepcopy(notebook);recovery['cells']=[]
def recovery_cell(identity,source,markdown=False):
    value=dict(cell_type='markdown' if markdown else 'code',id=identity,metadata={},source=source.splitlines(keepends=True))
    if not markdown:
        ast.parse(source.partition('\n')[2] if source.startswith('%%writefile ') else source)
        value.update(outputs=[],execution_count=None)
    recovery['cells'].append(value)
recovery_cell('purpose','# Khôi phục test từ best.pt — không train lại\n\n'
    'Sửa lỗi CUDA OOM do truyền toàn bộ danh sách ảnh vào predict. Giữ runtime Kaggle hiện tại '
    'và Input đã gắn. Chạy lần lượt; nếu best.pt không còn thì dừng, không tự train model mới.\n',True)
recovery_cell('setup', '''import os, sys, json, subprocess, ast
from pathlib import Path
RUNTIME=Path('/kaggle/working/cvfootball_runtime')
ROOT=Path('/kaggle/working/cvfootball_gpt')
run=ROOT/'project_GPT/runs/kaggle_yolo11s_1280_4roles_2gpu_train_v1'
config_path=run/'config.json'
assert config_path.is_file(), 'Chưa có config của lượt main train; kiểm tra đúng runtime/run.'
assert (run/'train/weights/best.pt').is_file(), 'Thiếu best.pt main train. Không dùng model smoke thay thế.'
assert (run/'training_summary.json').is_file(), 'Thiếu summary main train.'
PYTHON=RUNTIME/f'venv_py{sys.version_info.major}{sys.version_info.minor}'/'bin/python'
assert PYTHON.is_file(), 'Venv của lượt train không còn; cần khôi phục runtime.'
# Chỉ đổi batch inference; không đổi config/optimizer/batch train đã lưu.
(run/'evaluation_overrides.json').write_text(json.dumps({'eval_batch':2}),encoding='utf-8')
env={**os.environ,'PYTHONPATH':str(RUNTIME),'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1',
     'YOLO_AUTOINSTALL':'False','MPLBACKEND':'Agg'}
''')
recovery_cell('explain-pipeline','## Sửa pipeline\n\nChia danh sách ảnh thành batch nhỏ trước khi gọi predict.\n',True)
recovery_cell('pipeline','%%writefile /kaggle/working/cvfootball_runtime/cvfootball/pipeline.py\n'+modules['cvfootball/pipeline.py'])
recovery_cell('explain-runner','## Worker chỉ đánh giá\n\nChế độ evaluate đọc best.pt đã train và xuất báo cáo/video.\n',True)
recovery_cell('runner','%%writefile /kaggle/working/cvfootball_runtime/runner.py\n'+modules['runner.py'])
recovery_cell('explain-evaluate','## Chạy lại test\n\nMột worker mới giải phóng bộ nhớ còn giữ từ lượt lỗi. Không gọi train hay DDP.\n',True)
helper=''.join(next(c for c in notebook['cells'] if c['id']=='worker-helper')['source'])
recovery_cell('evaluate','AUTO_BROWSER_DOWNLOAD=True\nPROGRESS_SECONDS=5\n'+helper+"\nrun_worker('evaluate')\nprint('Videos:',ROOT/'videos')\nprint('Bundle:',ROOT.parent/'cvfootball_results.zip')\n")
(PROJECT/'notebooks/05_kaggle_recover_test_only.ipynb').write_text(json.dumps(recovery,ensure_ascii=False,indent=2),encoding='utf-8')
# Export this cell separately so an existing Kaggle session can be repaired in place.
install_cell=next(c for c in notebook['cells'] if c['id']=='install')
(DEST/'install_runtime_cell.py').write_text(''.join(install_cell['source']),encoding='utf-8')
print(target)
print(DEST/'kaggle_train_4h_one_cell.py')
print(f"Teaching notebook: {sum(c['cell_type']=='code' for c in notebook['cells'])} code cells, "
      f"{sum(c['cell_type']=='markdown' for c in notebook['cells'])} Markdown cells; Python syntax verified")
