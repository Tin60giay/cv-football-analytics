from roles import *
import time,subprocess,hashlib
assert hashlib.sha256(Path('experiments/round6/roles.py').read_bytes()).hexdigest().upper() in (root/'locked.txt').read_text()
for s in ['M116',*hold[:2]]:
    while not (bench/f'{s}_tracks.csv').exists():time.sleep(4)
    time.sleep(1)
    subprocess.run([sys.executable,'experiments/round6/roles.py',s,s],check=True)
    if s.startswith('SNGS'):
        subprocess.run([sys.executable,'experiments/round6/tactics.py',s,s],check=True)
pd.concat([pd.read_csv(root/f'{s}.csv') for s in hold]).to_csv(root/'hold.csv',index=False)
