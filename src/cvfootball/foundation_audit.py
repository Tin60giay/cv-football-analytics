"""Inspect original annotations and real images before spending a training budget."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from .data import NAMES, atomic_json


def audit_dataset(data, config, output):
    import cv2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    splits={'train':set(config['train_games']),'val':set(config['val_games']),
            'regression':set(config['regression_games'])}
    if any(splits[a]&splits[b] for a,b in [('train','val'),('train','regression'),('val','regression')]):
        raise ValueError('Game overlap between splits')
    rows=[];images=[];bad=[]
    for split,games in splits.items():
        for seq,m in sorted(data.clips.items()):
            if m['game'] not in games:continue
            w,h,n=[int(m['info'][k]) for k in ('imwidth','imheight','seqlength')]
            gt=data.gt(seq);scale=config['imgsz']/max(w,h)
            invalid=(~np.isfinite(gt[['x1','y1','x2','y2']]).all(axis=1) |
                     (gt.w<=0)|(gt.h<=0)|(gt.frame<0)|(gt.frame>=n))
            if invalid.any():bad.extend(gt[invalid].assign(seq=seq,split=split).to_dict('records'))
            duplicate=gt.duplicated(['frame','gt_id']).sum()
            if duplicate:raise ValueError(f'{seq}: duplicate frame/GT identity: {duplicate}')
            for role,g in gt[~invalid].groupby('cls'):
                short=np.minimum(g.w,g.h)*scale
                rows.append(dict(split=split,seq=seq,game=m['game'],cls=role,boxes=len(g),
                    short_px_median=float(short.median()),short_px_p10=float(short.quantile(.1)),
                    below4px=int((short<4).sum()),below8px=int((short<8).sum()),
                    clipped_boxes=int(((g.x1<0)|(g.y1<0)|(g.x2>w)|(g.y2>h)).sum())))
            # This is a sparse duplicate/blur audit, explicitly not an exhaustive image audit.
            for f in np.linspace(0,n-1,3,dtype=int):
                payload=data.image_bytes(seq,int(f));img=data.image(seq,int(f))
                images.append(dict(split=split,seq=seq,frame=int(f),sha256=hashlib.sha256(payload).hexdigest(),
                    blur_laplacian=float(cv2.Laplacian(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),cv2.CV_64F).var())))
    stats=pd.DataFrame(rows);sample=pd.DataFrame(images)
    stats.to_csv(output/'annotation_sizes.csv',index=False);sample.to_csv(output/'image_sample_audit.csv',index=False)
    pd.DataFrame(bad).to_csv(output/'invalid_annotations.csv',index=False)
    duplicates=sample.groupby('sha256').filter(lambda g:g['split'].nunique()>1)
    duplicates.to_csv(output/'cross_split_duplicate_samples.csv',index=False)
    summary=dict(imgsz=config['imgsz'],invalid_boxes=len(bad),cross_split_duplicate_sample_rows=len(duplicates),
        image_audit_scope='3 evenly spaced frames per clip; not exhaustive',
        split_games={k:sorted(v) for k,v in splits.items()},
        regression_is_previously_seen=True,
        calibration='No supplied pitch calibration: physical speed, offside and foul risk are not validated outputs.')
    atomic_json(output/'audit.json',summary)
    grouped=stats.groupby(['split','cls'])[['boxes','below4px','below8px']].sum()
    grouped.to_csv(output/'class_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    grouped.boxes.unstack(0).plot.bar(ax=axes[0],rot=15,title='Original GT boxes / split')
    for split in splits:
        sub=stats[stats.split==split].groupby('cls')[['boxes','below8px']].sum()
        axes[1].plot(sub.index,100*sub.below8px/sub.boxes,marker='o',label=split)
    axes[1].set_title('GT short side < 8 pixels after resize');axes[1].set_ylabel('% boxes');axes[1].legend()
    fig.tight_layout();fig.savefig(output/'data_audit.png',dpi=140);plt.close(fig)
    # Zero-area source boxes are quarantined by the label converter; do not turn
    # one known degenerate annotation into a reason to discard a whole dataset.
    fatal=any(not np.isfinite([r[k] for k in ('x1','y1','x2','y2')]).all() or r['frame']<0 for r in bad)
    if fatal or len(duplicates):raise ValueError(f'Data audit failed; review {output}/audit.json')
    return summary
