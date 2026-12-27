"""Real renamed detector and pinned SportsMOT conversion with exact asset helper."""
from pathlib import Path
import hashlib
import json
import shutil
import sys
from unittest.mock import patch
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT/'kaggle'))
from resolve_v7_assets import resolve_v7_assets,digest_file
root=PROJECT/'outputs/upstream_upgrade_v7/qa/asset_resolution'/f'py{sys.version_info.major}{sys.version_info.minor}'
input_root=root/'input';source=input_root/'models/tun1kit/fuutbul-detection-v1/pytorch/default/1'
source.mkdir(parents=True,exist_ok=True)
shutil.copy2(PROJECT/'assets/models/detector_best34.pt',source/'best.pt')
expected={n:digest_file(PROJECT/'assets/models'/n) for n in ['detector_best34.pt','osnet_sportsmot_state.pt']}
# The download itself is tested separately. Here serve the exact previously
# verified public checkpoint to exercise schema probe + safe conversion on 3.11/3.14.
with patch('urllib.request.urlopen',side_effect=lambda *a,**k:(PROJECT/'assets/models/osnet_sportsmot.pth.tar').open('rb')):
    models=resolve_v7_assets(root/'working',root/'runtime',sys.executable,expected,str(source),str(input_root))
import torch
actual=torch.load(models/'osnet_sportsmot_state.pt',map_location='cpu',weights_only=True)
reference=torch.load(PROJECT/'assets/models/osnet_sportsmot_state.pt',map_location='cpu',weights_only=True)
assert actual.keys()==reference.keys()
assert all(torch.equal(actual[k],reference[k]) for k in reference)
record=dict(renamed_best_input_resolved=True,detector_4role_schema_checked=True,
    converted_sports_state_tensors_equal=True,python=sys.version,training_performed=False)
(root/'checks.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))
