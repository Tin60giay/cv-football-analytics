"""Get the two TeamTrack test clips and tables from TrackBench."""
from pathlib import Path
import requests
base=Path('datasets/round11')
base.mkdir(parents=True,exist_ok=True)
for item in ['sequences.parquet','splits.parquet','annotations/boxes.parquet','videos/F_20220220_1_1680_1710.mp4','videos/F_20220220_1_1710_1740.mp4']:
    path=base/Path(item).name
    if not path.exists():
        r=requests.get('https://huggingface.co/datasets/trackbench/teamtrack/resolve/main/'+item,timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
