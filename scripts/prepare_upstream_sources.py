"""Copy explicitly MIT-licensed components and record pinned upstream provenance."""
from pathlib import Path
import json
import shutil
import subprocess
import hashlib

PROJECT=Path(__file__).resolve().parents[1];upstream=PROJECT/'references/upstream'
vendor=PROJECT/'src/cvfootball/vendor';vendor.mkdir(exist_ok=True)
(vendor/'__init__.py').write_text('"""Attributed third-party components; see adjacent licenses and provenance."""\n')
source=upstream/'Deep-EIoU/Deep-EIoU/reid/torchreid/models/osnet.py'
shutil.copy2(source,vendor/'osnet.py')
shutil.copy2(upstream/'Deep-EIoU/Deep-EIoU/reid/LICENSE',vendor/'OSNET_LICENSE.txt')
shutil.copy2(upstream/'gta-link/LICENSE',vendor/'GTA_LINK_LICENSE.txt')
records=[]
for name in ['Deep-EIoU','gta-link','sn-gamestate','GTATrack-STC2025','sportsreid','sahi']:
    root=upstream/name
    commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    remote=subprocess.check_output(['git','-C',str(root),'remote','get-url','origin'],text=True).strip()
    records.append(dict(name=name,commit=commit,url=remote))
result=dict(repositories=records,copied=[dict(source=str(source.relative_to(PROJECT)),target='src/cvfootball/vendor/osnet.py',
    sha256=hashlib.sha256(source.read_bytes()).hexdigest(),license='MIT, Kaiyang Zhou 2018')],
    notes=['Deep-EIoU tracker has no separate license file in this checkout: studied, not vendored.',
           'GTA connector is independently adapted from the documented approach; MIT notice retained.',
           'SoccerNet GameState GPLv3 code studied for team/role aggregation; not silently copied into MIT modules.'])
(PROJECT/'references/upstream_manifest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
