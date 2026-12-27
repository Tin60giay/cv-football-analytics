from screen import ROOT,VAL,REG
from cvfootball.data import SoccerData
from shutil import copyfile
d=SoccerData(ROOT.parents[2])
out=ROOT/'cache'
out.mkdir(exist_ok=True)
for i in VAL+REG:
    s='SNMOT-'+str(i)
    assert d.clips[s]['game']==('9' if i in VAL else '8')
    d.gt(s).to_csv(out/(s+'_gt.csv'),index=False)
    for kind in ['raw','ball_trajectory','people']:
        tag='baseline' if i in VAL and kind!='people' else 'moderate'
        file=s+'_'+kind+'.csv'
        copyfile(ROOT.parents[1]/'outputs/upstream_upgrade_v7'/tag/file,out/file)
