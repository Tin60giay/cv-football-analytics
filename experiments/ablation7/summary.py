"""Freeze choices on game 9 before ever reading game 8 in this report."""
from pathlib import Path
import json,sys
import pandas as pd, numpy as np
root=Path('outputs/ablation7')
val=[151,157,163,170]
test=[136,139,145]
tags=['v7','v8','11m']
names={'v7':'V7 · YOLO11s','v8':'V8 · YOLO26m','11m':'YOLO11m'}
methods={'A':'BoT-SORT','B':'BoT-SORT + OSNet','C':'BoT-SORT + OSNet + GTA-Link','D':'Deep-EIoU','E':'Deep-EIoU + OSNet','F':'Deep-EIoU + OSNet + GTA-Link'}
rates=['idf1','mota','precision','recall','team_acc','coverage']
counts=['num_switches','num_fragmentations','num_false_positives','num_misses','matched','removed']
keys=['model','game','method','vote','pitch','code']
def load(clips):
    data=[]
    for n in clips:
        for k in tags:
            df=pd.read_csv(root/str(n)/(k+'_scores.csv'))
            assert (df.model==k).all() and (df['clip']==n).all() and (df.game==(9 if n in val else 8)).all()
            assert len(df)==24 and not df.duplicated(['method','vote','pitch']).any()
            assert np.isfinite(df[rates+counts]).all().all()
            assert (df.team_acc<=df.coverage+1e-8).all()
            assert df.groupby(['method','pitch']).idf1.nunique().max()==1
            data.append(df)
    x=pd.concat(data,ignore_index=True)
    x['code']=x.method+np.where(x.vote==1,'+V','')+np.where(x.pitch==1,'+P','')
    x[counts]=x[counts].astype(int)
    return x
def aggregate(df):
    a=df.groupby(keys,as_index=False).agg({**dict.fromkeys(rates,'mean'),**dict.fromkeys(counts,'sum')})
    a['steps']=a.method.map(dict(A=0,B=1,C=2,D=0,E=1,F=2))+a.vote+a.pitch
    return a.sort_values(['model','game','idf1','team_acc','num_switches','mota','steps','code'],ascending=[True,False,False,False,True,False,True,True])
def lock():
    x=load(val)
    a=aggregate(x)
    chosen={}
    for tag in tags:
        s=a[a.model==tag]
        w=s.iloc[0]
        chosen[tag]=dict(code=w.code,tracker='BoT-SORT' if w.method in 'ABC' else 'Deep-EIoU',osnet=w.method in 'BCEF',gta_link=w.method in 'CF',offline_teams=bool(w.vote),pitch_filter=bool(w.pitch),low_switch=s.sort_values('num_switches',kind='stable').iloc[0].code,max_mota=s.sort_values('mota',ascending=False,kind='stable').iloc[0].code)
        chosen[tag]['omit_one_clip']={str(n):aggregate(x[(x.model==tag)&(x['clip']!=n)]).iloc[0].code for n in val}
    cfg=dict(select_on=val,check_on=test,detector=dict(imgsz=1280,conf=.25,iou=.7,batch=10,precision='FP16'),tracker=dict(high=.30,low=.10,new=.40,buffer=50,match=.80,proximity=.5,appearance_bot=.8,appearance_deep=.25,gta_merge=.4),selected=chosen)
    f=root/'selected.json'
    if f.exists():assert json.loads(f.read_text())==cfg
    else:f.write_text(json.dumps(cfg,indent=2),encoding='utf8')
    a.to_csv(root/'validation.csv',index=False)
    print(chosen)
    return chosen
def summarize():
    chosen=lock()
    x=load(val+test);a=aggregate(x)
    x.to_csv(root/'all_clips.csv',index=False)
    a.to_csv(root/'summary.csv',index=False)
    main=a[a.apply(lambda r:r.code==chosen[r.model]['code'],axis=1)]
    main.to_csv(root/'chosen_results.csv',index=False)
    print(main[['model','game','code','idf1','num_switches','mota','team_acc']].to_string(index=False))
    effects=[]
    for (tag,game),s in x.groupby(['model','game']):
        table=s.set_index(['code','clip'])
        for before,after in [('A','B'),('B','C'),('D','E'),('E','F'),('A','D'),('B','E'),('C','F'),('A',chosen[tag]['code']),('F+V+P',chosen[tag]['code'])]+[(m,m+v) for m in methods for v in ['+V','+P']]:
            diff=table.loc[after][rates+counts]-table.loc[before][rates+counts]
            effects.append(dict(model=tag,game=game,before=before,after=after,n=len(diff),wins_idf1=int((diff.idf1>0).sum()),**diff[rates].mean(),**diff[counts].sum()))
    pd.DataFrame(effects).drop_duplicates().to_csv(root/'paired_deltas.csv',index=False)
    return x,a,chosen
if __name__=='__main__':
    if 'lock' in sys.argv:lock()
    else:summarize()

