from pathlib import Path
import pandas as pd, numpy as np, cv2
out=Path(__file__).resolve().parent
summary=pd.read_csv(out/'summary.csv')
events=[]
for i,r in summary.iterrows():
 s=int(r['clip']);d=pd.read_csv(out/f'{s}.csv')
 assert len(d)==750 and np.array_equal(d.frame,np.arange(750))
 assert (d.team.isin([-1,0,1])).all() and d.loc[d.state.isin(['pass','carry']),'holder'].isna().all()
 assert (d.loc[d.state.isin(['duel','lost','unassigned']),'team']==-1).all()
 assert abs(r.A_sec+r.B_sec+r.unknown_sec-30)<.001
 assert abs(r.A_pct+r.B_pct-100)<.01
 assert (d.t0==(d.team==0).cumsum()).all() and (d.t1==(d.team==1).cumsum()).all()
 for _,g in d.groupby(d[['state','holder','team']].fillna(-1).ne(d[['state','holder','team']].fillna(-1).shift()).any(axis=1).cumsum()):
    a=g.iloc[0];events.append(dict(clip=s,video_sec=30*i+a.frame/25,start_frame=a.frame,end_frame=g.frame.iloc[-1],duration=len(g)/25,state=a.state,holder=a.holder,team=a.team))
pd.DataFrame(events).to_csv(out/'events.csv',index=False)
for file in [*out.glob('VAR_*.mp4'),out/'Ball_Possession_VAR.mp4']:
 v=cv2.VideoCapture(str(file));n=5250 if file.name.startswith('Ball') else 750
 assert v.isOpened() and v.get(7)==n and v.get(5)==25,(file,v.get(7))
 for f in range(n-1,-1,-750):
    v.set(1,f);ok,im=v.read();assert ok and im.shape==(840,1280,3)
 v.release();print(file.name,n)
