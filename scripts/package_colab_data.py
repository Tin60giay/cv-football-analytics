"""Package the existing YOLO split and three raw demo clips for manual Drive upload."""
import hashlib
import json
import os
from pathlib import Path
import zipfile

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
RUN = PROJECT/'runs/local_yolo11s_img1280_4h_20261012'
state = json.loads((RUN/'status.json').read_text(encoding='utf-8'))
dataset = Path(state['data_yaml']).parent
manifest = json.loads((dataset/'manifest.json').read_text(encoding='utf-8'))
config = json.loads((PROJECT/'configs/local_4h.json').read_text(encoding='utf-8'))
export = PROJECT/'colab_upload'
export.mkdir(exist_ok=True)
output = export/'cvfootball_colab_data_v1.zip'
staged = output.with_suffix('.zip.part')
yaml = '''path: /content/cvfootball_data/dataset
train: images/train
val: images/val
test: images/test
names:
  0: player
  1: goalkeeper
  2: referee
  3: ball
'''
demo_counts = {}
with zipfile.ZipFile(staged,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as dest:
    for subset,count in manifest['counts'].items():
        images=sorted((dataset/'images'/subset).glob('*.jpg'))
        labels=sorted((dataset/'labels'/subset).glob('*.txt'))
        assert len(images)==len(labels)==count,(subset,len(images),len(labels),count)
        assert {p.stem for p in images}=={p.stem for p in labels}
        for path in images+labels:
            dest.write(path,'dataset/'+path.relative_to(dataset).as_posix())
        print(f'Packaged {subset}: {count} images and labels',flush=True)
    dest.writestr('dataset/data.yaml',yaml)
    dest.writestr('dataset/manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    # Copy source JPG frames and MOT metadata; no synthetic frames or rendered predictions.
    pending=set(config['demo_clips'])
    for split in ('train','test'):
        if not pending:break
        with zipfile.ZipFile(ROOT/'data/SoccerNet/tracking'/f'{split}.zip') as source:
            for name in source.namelist():
                if not name.endswith('/seqinfo.ini'):continue
                prefix=name[:-len('seqinfo.ini')]
                seq=prefix.rstrip('/').split('/')[-1]
                if seq not in pending:continue
                for suffix in ('seqinfo.ini','gameinfo.ini','gt/gt.txt'):
                    dest.writestr(f'demo/{seq}/{suffix}',source.read(prefix+suffix))
                for frame in range(1,config['demo_frames']+1):
                    suffix=f'img1/{frame:06d}.jpg'
                    dest.writestr(f'demo/{seq}/{suffix}',source.read(prefix+suffix))
                demo_counts[seq]=config['demo_frames'];pending.remove(seq)
                print(f'Packaged raw demo {seq}: {config["demo_frames"]} frames',flush=True)
    assert not pending,f'Missing demos: {pending}'
    bundle=dict(version=1,dataset_counts=manifest['counts'],demo_frames=demo_counts,
                colab_extract_root='/content/cvfootball_data',dataset_yaml='dataset/data.yaml',
                source_split='same dataset used in local experiment; no resampling',
                test_interpretation='Game 8 is regression, not untouched test')
    dest.writestr('bundle_manifest.json',json.dumps(bundle,indent=2))
    dest.writestr('README.txt','Extract into /content/cvfootball_data. YOLO YAML: dataset/data.yaml.\n'
                 'Raw demos: demo/SNMOT-*/img1. MOT GT is source 1-based frames, unmodified.\n'
                 'Dataset: 5025 train + 1000 val + 570 regression images.\n'
                 'Class IDs: 0 player, 1 goalkeeper, 2 referee, 3 ball.\n'
                 'Game 8 is previously used regression; not an untouched test.\n'
                 'No checkpoint or training code is included in this DATA bundle.\n')
print('Checking ZIP CRC...',flush=True)
with zipfile.ZipFile(staged) as packed:
    assert packed.testzip() is None
os.replace(staged,output)
with output.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
receipt=dict(file=str(output),bytes=output.stat().st_size,sha256=digest,**bundle)
(export/'package_manifest.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps(receipt,indent=2),flush=True)
