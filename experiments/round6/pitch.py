import sys
sys.path.insert(0,'experiments/bench5')
from predict import *
from truth import setup
import people
for s in ['SNGS-051','SNGS-032']:
    people.gmc(s)
for s in ['SNGS-051','SNGS-032']:
    for name in ['SV_kp','SV_lines']:
        infer.run(name,GSR(),[s],frames,out)
    while not (out/f'gmc{s}.npy').exists():time.sleep(3)
    setup(s)
