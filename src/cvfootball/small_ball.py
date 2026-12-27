"""Overlapping tile inference for small balls, following SAHI's slicing principle.

Independent implementation; outputs stay in original image coordinates. Tiled
predictions require their own validation threshold and cannot be called observed
merely because a trajectory was interpolated.
"""
import numpy as np


def sliced_ball_predictions(model,img,device=0,imgsz=1280,conf=.05,batch=2):
    h,w=img.shape[:2];regions=[]
    for top in [0,int(.42*h)]:
        for left in [0,int(.42*w)]:
            right=min(w,left+int(.58*w));bottom=min(h,top+int(.58*h))
            regions.append((left,top,right,bottom))
    rows=[]
    ball_id=next(int(k) for k,v in model.names.items() if v=='ball')
    for start in range(0,len(regions),batch):
        part=regions[start:start+batch]
        images=[img[t:b,l:r] for l,t,r,b in part]
        results=model.predict(images,device=device,imgsz=imgsz,conf=conf,classes=[ball_id],
                              iou=.5,quantize=16,verbose=False)
        for result,(left,top,_,_) in zip(results,part):
            boxes=result.boxes.data.cpu().numpy().copy()
            for box in boxes:
                box[[0,2]]+=left;box[[1,3]]+=top
                rows.append(box[:5])
    return np.asarray(rows,np.float32).reshape(-1,5)


def merge_ball_candidates(full,tiled,iou_threshold=.5):
    import torch
    from torchvision.ops import nms
    boxes=np.concatenate([np.asarray(full).reshape(-1,5),np.asarray(tiled).reshape(-1,5)])
    if not len(boxes):return boxes
    keep=nms(torch.from_numpy(boxes[:,:4].astype(np.float32)),torch.from_numpy(boxes[:,4].astype(np.float32)),iou_threshold)
    return boxes[keep.numpy()]
