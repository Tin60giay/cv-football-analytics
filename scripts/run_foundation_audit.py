from pathlib import Path
import json
import sys
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT/'src'))
from cvfootball.data import SoccerData
from cvfootball.foundation_audit import audit_dataset
data=SoccerData(PROJECT.parent)
try:
    config=dict(imgsz=1280,train_games=['4','6'],val_games=['9'],regression_games=['8'])
    print(json.dumps(audit_dataset(data,config,PROJECT/'outputs/upstream_upgrade_v7/data_audit'),indent=2))
finally:data.close()
