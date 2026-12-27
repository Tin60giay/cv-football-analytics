"""Reviewable detector FP/FN evidence. Never converts unreviewed FPs to labels."""
from pathlib import Path
import numpy as np
import pandas as pd
from .data import NAMES
from .pipeline import greedy_hits, iou


def diagnose_detections(raw,gt,thresholds,output,data=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);cases=[];summary=[]
    for role in NAMES:
        p=raw[(raw.cls==role)&(raw.conf>=thresholds[role])];g=gt[gt.cls==role]
        groups=dict(tuple(g.groupby(['seq','frame'])))
        tp=0
        for key,pp in p.groupby(['seq','frame']):
            gg=groups.get(key,g.iloc[:0]);hit=greedy_hits(pp,gg);tp+=int(hit.hit.sum())
            for r in hit[~hit.hit].to_dict('records'):
                other=gt[(gt.seq==key[0])&(gt.frame==key[1])]
                overlaps=iou([[r[k] for k in ('x1','y1','x2','y2')]],other[['x1','y1','x2','y2']]).reshape(-1)
                nearest=other.iloc[int(overlaps.argmax())]['cls'] if len(overlaps) and overlaps.max()>=.5 else 'background_or_unannotated'
                cases.append(dict(r,kind='FP',overlaps_gt_role=nearest))
        summary.append(dict(cls=role,threshold=thresholds[role],TP=tp,FP=len(p)-tp,FN=len(g)-tp,
            precision=tp/max(len(p),1),recall=tp/max(len(g),1)))
        # A unique Hungarian match would also work; greedy confidence order is the
        # same IoU50 operating-point protocol used for threshold selection.
        for key,gg in groups.items():
            pp=p[(p.seq==key[0])&(p.frame==key[1])].sort_values('conf',ascending=False)
            used=set();scores=iou(pp[['x1','y1','x2','y2']],gg[['x1','y1','x2','y2']])
            for scores_row in scores:
                available=[j for j in range(len(gg)) if j not in used]
                if not available:break
                j=max(available,key=lambda j:scores_row[j])
                if scores_row[j]>=.5:used.add(j)
            for j,r in enumerate(gg.to_dict('records')):
                if j not in used:cases.append(dict(r,kind='FN',conf=0.,overlaps_gt_role=role))
    table=pd.DataFrame(cases);table.to_csv(output/'failure_cases.csv',index=False)
    pd.DataFrame(summary).to_csv(output/'role_precision_recall.csv',index=False)
    if data is not None and len(table):
        import cv2
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        # Equal slots per class/type, rather than letting numerous players hide ball/GK errors.
        selected=[]
        for role in NAMES:
            for kind in ['FP','FN']:
                sub=table[(table.cls==role)&(table.kind==kind)].sort_values('conf',ascending=False)
                if len(sub):selected.append(sub.iloc[0])
        fig,axes=plt.subplots(2,4,figsize=(16,8));axes=axes.ravel()
        for ax in axes:ax.axis('off')
        for ax,row in zip(axes,selected):
            img=data.image(row.seq,int(row.frame));h,w=img.shape[:2]
            x1,y1,x2,y2=[int(row[k]) for k in ('x1','y1','x2','y2')]
            pad=max(30,x2-x1,y2-y1)//2
            crop=img[max(0,y1-pad):min(h,y2+pad),max(0,x1-pad):min(w,x2+pad)].copy()
            cv2.rectangle(crop,(x1-max(0,x1-pad),y1-max(0,y1-pad)),
                (x2-max(0,x1-pad),y2-max(0,y1-pad)),(0,0,255),1)
            ax.imshow(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
            ax.set_title(f'{row.cls} {row.kind} | {row.seq}:{int(row.frame)}\nGT overlap: {row.overlaps_gt_role}',fontsize=9)
        fig.tight_layout();fig.savefig(output/'failure_gallery.png',dpi=140);plt.close(fig)
    return summary
