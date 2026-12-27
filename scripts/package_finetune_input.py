"""Bundle the user's exact best checkpoint for a Kaggle Input upload."""
from pathlib import Path
import hashlib
import json
import zipfile

PROJECT=Path(__file__).resolve().parents[1]
source=Path('downloads/cvfootball_results/run/train/weights/best.pt')
digest=hashlib.sha256(source.read_bytes()).hexdigest()
expected='7e59027f3cc1e270292fb12bfb52a6879331dc35eb50dbf583f73a4e4280703e'
assert digest==expected,'Wrong source checkpoint'
output=PROJECT/'kaggle/v6/best_epoch34_kaggle_input.zip'
with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:
    archive.write(source,'best.pt')
    archive.writestr('provenance.json',json.dumps(dict(source=str(source),sha256=digest,
        best_epoch=34,main_training_completed_epochs=54,classes=['player','goalkeeper','referee','ball']),indent=2))
    archive.writestr('README.txt','Upload this zip as a Kaggle Dataset/Input. V6 finds best.pt by SHA256.\n'
        'These are original trained weights, not smoke weights. No optimizer resume: start a new fine-tune run.\n')
print(output)
print('Bytes:',output.stat().st_size,'| source SHA256:',digest)
