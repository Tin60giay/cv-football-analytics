from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

from .data import NAMES, SoccerData, atomic_json


def iou(a, b):
    a, b = np.asarray(a).reshape(-1, 4), np.asarray(b).reshape(-1, 4)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(hi - lo, 0).prod(-1)
    aa = np.maximum(a[:, 2:] - a[:, :2], 0).prod(-1)
    bb = np.maximum(b[:, 2:] - b[:, :2], 0).prod(-1)
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


def greedy_hits(p, g, center=False):
    p = p.sort_values("conf", ascending=False)
    used, hit = set(), []
    if not len(g):
        return p.assign(hit=False)
    scores = iou(p[["x1", "y1", "x2", "y2"]], g[["x1", "y1", "x2", "y2"]])
    if center:
        pc = (p[["x1", "y1"]].to_numpy() + p[["x2", "y2"]].to_numpy()) / 2
        gc = (g[["x1", "y1"]].to_numpy() + g[["x2", "y2"]].to_numpy()) / 2
        dist = np.linalg.norm(pc[:, None] - gc[None], axis=-1)
        scores = np.where(dist <= 10, 1 - dist / 11, 0)
    for row in scores:
        available = np.array([j not in used for j in range(len(g))])
        row = np.where(available, row, -1)
        j = int(row.argmax())
        good = row[j] > 0 if center else row[j] >= .5
        if good:
            used.add(j)
        hit.append(bool(good))
    return p.assign(hit=hit)


def threshold_report(raw, gt, output):
    frames = set(zip(raw.seq, raw.frame))
    # Include frames with zero detections through the GT table, not only raw prediction frames.
    gcount = gt.groupby("cls").size()
    rows, thresholds = [], {}
    for cls in NAMES:
        pp, gg = raw[raw.cls == cls], gt[gt.cls == cls]
        bygt = {key: d for key, d in gg.groupby(["seq", "frame"])}
        hits = []
        for key, p in pp.groupby(["seq", "frame"]):
            hits.append(greedy_hits(p, bygt.get(key, gg.iloc[:0])))
        matched = pd.concat(hits) if hits else pp.assign(hit=False)
        for threshold in np.arange(.05, .81, .05):
            kept = matched[matched.conf >= threshold]
            tp = int(kept.hit.sum())
            precision, recall = tp / max(len(kept), 1), tp / max(int(gcount.get(cls, 0)), 1)
            rows.append(dict(cls=cls, conf=round(float(threshold), 2), precision=precision, recall=recall,
                             F1=2 * precision * recall / max(precision + recall, 1e-12),
                             predicted=len(kept), gt=int(gcount.get(cls, 0))))
        subset = [r for r in rows if r["cls"] == cls]
        best = max(subset, key=lambda r: (r["F1"], r["conf"]))
        thresholds[cls] = best["conf"]
    pd.DataFrame(rows).to_csv(output / "thresholds_val.csv", index=False)
    atomic_json(output / "selected_thresholds.json", dict(source="validation game 9 only", values=thresholds,
                purpose="raw detector operating-point report; tracker candidate gates are separate"))
    return thresholds


def raw_split(model, dataset, subset, config, output):
    files = sorted((dataset / "images" / subset).glob("*.jpg"))
    rows = []
    # A Python list is one loader batch in Ultralytics, regardless of batch= or stream=True.
    # Explicit chunks bound BOTH preprocessing tensors and inference activation memory.
    batch_size = int(config["batch"])
    if batch_size < 1:
        raise ValueError("Inference batch must be a positive integer")
    if not files:
        raise RuntimeError(f"No images for raw {subset} in {dataset}")
    for start in range(0, len(files), batch_size):
        chunk = files[start:start+batch_size]
        for result in model.predict([str(p) for p in chunk], stream=True, batch=batch_size,
                                    imgsz=config["imgsz"], conf=config["candidate_conf"], iou=config["nms_iou"],
                                    device=config["device"], quantize=16, verbose=False):
            seq, number = Path(result.path).stem.rsplit("_", 1)
            for b in result.boxes.data.cpu().numpy():
                rows.append(dict(seq=seq, frame=int(number)-1, cls=model.names[int(b[5])], conf=float(b[4]),
                                 x1=float(b[0]), y1=float(b[1]), x2=float(b[2]), y2=float(b[3])))
        if start == 0 or (start+batch_size)//batch_size % 25 == 0 or start+batch_size >= len(files):
            print(f"Raw {subset}: {min(start+batch_size,len(files))}/{len(files)} images", flush=True)
    raw = pd.DataFrame(rows, columns=["seq", "frame", "cls", "conf", "x1", "y1", "x2", "y2"])
    raw.to_csv(output / f"raw_{subset}.csv", index=False)
    data = SoccerData(config["workspace"])
    groups = defaultdict(set)
    for p in files:
        seq, number = p.stem.rsplit("_", 1)
        groups[seq].add(int(number)-1)
    gt = pd.concat([data.gt(q)[data.gt(q).frame.isin(fs)].assign(seq=q) for q, fs in groups.items()], ignore_index=True)
    gt.to_csv(output / f"gt_{subset}.csv", index=False)
    data.close()
    return raw, gt


def jersey_feature(img, box, others):
    x1, y1, x2, y2 = map(int, box)
    h, w = y2-y1, x2-x1
    if h < 24 or w < 10:
        return None
    torso = [max(0, x1+int(.2*w)), max(0, y1+int(.15*h)), min(img.shape[1], x2-int(.2*w)),
             min(img.shape[0], y1+int(.55*h))]
    crop = img[torso[1]:torso[3], torso[0]:torso[2]]
    if not crop.size:
        return None
    area = max((torso[2]-torso[0])*(torso[3]-torso[1]), 1)
    for other in others:
        lo = np.maximum(torso[:2], other[:2])
        hi = np.minimum(torso[2:], other[2:])
        if np.maximum(hi-lo, 0).prod() / area > .25:
            return None
    if cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < 20:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    grass = (hsv[:, 0] >= 30) & (hsv[:, 0] <= 90) & (hsv[:, 1] >= 40)
    keep = lab[~grass]
    if len(keep) < 8:
        return None
    return np.r_[np.median(keep, axis=0), np.mean(keep, axis=0)]


class TeamEstimator:
    def __init__(self, features, seed):
        self.ok = len(features) >= 20
        self.history = defaultdict(lambda: deque(maxlen=30))
        self.last_team = {}
        if not self.ok:
            return
        x = np.array(features)
        self.mu, self.sd = x.mean(0), x.std(0)+1e-6
        z = (x-self.mu)/self.sd
        km = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(z)
        self.centers = km.cluster_centers_[np.argsort(-km.cluster_centers_[:, 0])]
        self.max_distance = max(1., np.percentile(np.linalg.norm(z[:, None]-self.centers[None], axis=-1).min(1), 95)*1.3)

    def predict(self, feature, tid, confidence):
        if self.ok and feature is not None and confidence >= .4:
            d = np.linalg.norm((feature-self.mu)/self.sd-self.centers, axis=1)
            ordered = np.sort(d)
            margin = (ordered[1]-ordered[0])/max(ordered[1], 1e-6)
            if d.min() <= self.max_distance and margin >= .15:
                self.history[tid].append((int(d.argmin()), float(margin*confidence)))
        history = self.history[tid]
        if len(history) < 3:
            return -1, 0.
        votes = np.array([sum(w for team, w in history if team == t) for t in (0, 1)])
        team = int(votes.argmax())
        certainty = float(votes.max()/max(votes.sum(), 1e-6))
        if certainty < .7:
            return -1, certainty
        # Deliberately report sustained contradictory evidence instead of freezing an old label forever.
        self.last_team[tid] = team
        return team, certainty


class BallTrajectory:
    def __init__(self, max_gap):
        self.max_gap = max_gap
        self.center = self.box = self.previous = None
        self.velocity = np.zeros(2)
        self.gap = 0

    def update(self, candidates, min_conf):
        prediction = None if self.center is None else self.center+self.velocity
        choices = []
        for b in candidates:
            if b[4] < min_conf:
                continue
            center = (b[:2]+b[2:4])/2
            distance = 0. if prediction is None else float(np.linalg.norm(center-prediction))
            gate = min(300., 80.+np.linalg.norm(self.velocity)*2+self.gap*20)
            if prediction is None or distance <= gate:
                choices.append((float(b[4]) - distance/max(gate, 1)*.25, b, center))
        if choices:
            _, b, center = max(choices, key=lambda x: x[0])
            if self.center is not None:
                self.velocity = .5*self.velocity+.5*(center-self.center)
            self.center, self.box, self.gap = center, b[:4].copy(), 0
            return self.box.copy(), "observed", float(b[4])
        self.gap += 1
        if self.center is not None and self.gap <= self.max_gap:
            self.center += self.velocity
            self.box += np.r_[self.velocity, self.velocity]
            return self.box.copy(), "predicted", None
        self.center = self.box = None
        self.velocity[:] = 0
        return None, "missing", None


def draw_overlay(img, objects, balls, frame):
    # Plain ID numbers centered above the head, with no box, border or connector.
    height,width=img.shape[:2]
    scale=max(.8,min(1.25,width/1600))
    font=cv2.FONT_HERSHEY_SIMPLEX
    labels=[];occupied=[]
    for row in objects:
        x1,y1,x2,y2 = map(int, [row[k] for k in ["x1","y1","x2","y2"]])
        cx, w = (x1+x2)//2, x2-x1
        color = {0:(255,255,0),1:(255,0,255)}.get(row["team"], (170,170,170))
        color = {"referee":(0,255,255),"goalkeeper":(0,140,255)}.get(row["cls"],color)
        axes = max(10,int(w*.65)),max(4,int(w*.18))
        cv2.ellipse(img,(cx,y2),axes,0,-45,235,(0,0,0),5,cv2.LINE_AA)
        cv2.ellipse(img,(cx,y2),axes,0,-45,235,color,3,cv2.LINE_AA)
        text=str(int(row['track_id']))
        (tw,th),baseline=cv2.getTextSize(text,font,scale,2)
        left=max(3,min(width-tw-3,cx-tw//2))
        bottom=max(49+th,min(height-baseline-3,y1-baseline-8))
        # Move only upward when nearby IDs overlap; retain the head's x position.
        candidates=[]
        for level in range(4):
            candidate_bottom=max(49+th,bottom-level*(th+baseline+6))
            rect=(left-2,candidate_bottom-th-2,left+tw+2,candidate_bottom+baseline+2)
            area=sum(max(0,min(rect[2],r[2])-max(rect[0],r[0]))*
                     max(0,min(rect[3],r[3])-max(rect[1],r[1])) for r in occupied)
            candidates.append((area,level,candidate_bottom,rect))
        _,_,bottom,rect=min(candidates,key=lambda item:(item[0],item[1]))
        occupied.append(rect)
        labels.append((text,(left,bottom)))
    for row in balls:
        cx = int((row["x1"]+row["x2"])/2)
        top = int(row["y1"])-10
        poly = np.array([[cx-8,top-16],[cx+8,top-16],[cx,top]])
        color = (255,255,255) if row["source"]=="observed" else (150,150,150)
        cv2.drawContours(img,[poly],0,color,-1)
        cv2.drawContours(img,[poly],0,(0,0,0),1)
    for text,position in labels:
        cv2.putText(img,text,position,font,scale,(255,255,255),2,cv2.LINE_AA)
    cv2.rectangle(img,(0,0),(img.shape[1],42),(20,20,20),-1)
    cv2.putText(img,f'Frame {frame} | A cyan, B pink | gray player=unknown team | label=track ID',
                (15,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
    return img


def mot_iou_matrix(objects, hypotheses, max_iou=.5):
    """motmetrics IoU distance with explicit float64 conversion for NumPy 1 and 2.

    motmetrics 1.4 calls np.asfarray, removed in NumPy 2. Use its same boxiou
    implementation/gating here without changing NumPy globals or metric rules.
    """
    from motmetrics.distances import boxiou
    if np.size(objects)==0 or np.size(hypotheses)==0:
        return np.empty((0,0))  # Preserve motmetrics' empty-input contract.
    objects=np.asarray(objects,dtype=np.float64)
    hypotheses=np.asarray(hypotheses,dtype=np.float64)
    assert objects.ndim==2 and objects.shape[1]==4
    assert hypotheses.ndim==2 and hypotheses.shape[1]==4
    distances=1-boxiou(objects[:,None],hypotheses[None,:])
    return np.where(distances>max_iou,np.nan,distances)


def tracking_metrics(pred, gt, nframes):
    import motmetrics as mm
    pp = pred[pred.cls.isin(["player", "goalkeeper"]) & (pred.track_id >= 0)]
    gg = gt[gt.cls.isin(["player", "goalkeeper"])]
    pf, gf = dict(tuple(pp.groupby("frame"))), dict(tuple(gg.groupby("frame")))
    acc = mm.MOTAccumulator(auto_id=True)
    for f in range(nframes):
        a,b = pf.get(f,pp.iloc[:0]),gf.get(f,gg.iloc[:0])
        pxy = a[["x1","y1","x2","y2"]].to_numpy().copy()
        if len(pxy): pxy[:,2:] -= pxy[:,:2]
        dist = mot_iou_matrix(b[["x","y","w","h"]].to_numpy(),pxy,max_iou=.5)
        acc.update(b.gt_id.astype(int).tolist(),a.track_id.astype(int).tolist(),dist)
    metrics = ["idf1","mota","num_switches","num_fragmentations","precision","recall","num_false_positives","num_misses"]
    result = mm.metrics.create().compute(acc, metrics=metrics, name="clip").iloc[0].to_dict()
    # Best global permutation of cluster IDs per clip; conditional on an IoU-matched player detection.
    pairs=[]
    for f in range(nframes):
        a = pf.get(f,pp.iloc[:0]);b=gf.get(f,gg.iloc[:0])
        a,b=a[a.cls=="player"],b[b.cls=="player"]
        if not len(a) or not len(b):continue
        scores=iou(a[["x1","y1","x2","y2"]],b[["x1","y1","x2","y2"]])
        pi,gi=linear_sum_assignment(np.where(scores>=.5,-100-scores,0))
        for j,k in zip(pi,gi):
            if scores[j,k]>=.5:pairs.append((int(a.iloc[j].team),b.iloc[k].team))
    if pairs:
        known=sum(t in (0,1) for t,_ in pairs)
        correct=max(sum({0:"left",1:"right"}.get(t)==g for t,g in pairs),sum({0:"right",1:"left"}.get(t)==g for t,g in pairs))
        result.update(team_accuracy_matched=correct/len(pairs),team_known_coverage=known/len(pairs),team_matched_boxes=len(pairs))
    return result


def demo_clip(model, data, seq, config, output, thresholds, max_frames=None):
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.utils import YAML
    meta=data.clips[seq];n=min(int(meta["info"]["seqlength"]),max_frames or config["demo_frames"])
    fps=float(meta["info"]["framerate"])
    raw,byframe,features=[],{},[]
    started=time.perf_counter()
    progress_at=time.monotonic()
    for start in range(0,n,config["batch"]):
        frames=list(range(start,min(n,start+config["batch"])))
        images=[data.image(seq,f) for f in frames]
        results=model.predict(images,imgsz=config["imgsz"],conf=config["candidate_conf"],iou=config["nms_iou"],
                              device=config["device"],quantize=16,verbose=False)
        for f,img,res in zip(frames,images,results):
            boxes=res.boxes.data.cpu().numpy()
            byframe[f]=boxes
            for b in boxes:
                raw.append(dict(frame=f,cls=NAMES[int(b[5])],conf=float(b[4]),x1=float(b[0]),y1=float(b[1]),x2=float(b[2]),y2=float(b[3])))
            if f<config["team_warmup_frames"] and f%5==0:
                people=boxes[boxes[:,5]!=3]
                for j,b in enumerate(people):
                    if int(b[5])==0 and b[4]>=.45:
                        feat=jersey_feature(img,b[:4],np.delete(people,j,axis=0)[:,:4])
                        if feat is not None:features.append(feat)
        if time.monotonic()-progress_at >= config.get('progress_seconds',10) or frames[-1]+1==n:
            print(f'{seq}: detect {frames[-1]+1}/{n} frames',flush=True)
            progress_at=time.monotonic()
    pd.DataFrame(raw,columns=["frame","cls","conf","x1","y1","x2","y2"]).to_csv(output/f"{seq}_raw.csv",index=False)
    detect_seconds=time.perf_counter()-started
    args=SimpleNamespace(**YAML.load(Path(config["workspace"])/"project_GPT/configs/botsort_local.yaml"))
    assert not args.with_reid, "This first local baseline explicitly uses GMC without an unvalidated ReID encoder"
    tracker=BOTSORT(args)
    team=TeamEstimator(features,config["seed"])
    ball=BallTrajectory(config["ball_max_prediction_gap"])
    roles=defaultdict(lambda:np.zeros(3))
    output_rows,ball_rows=[],[]
    first=data.image(seq,0);h,w=first.shape[:2]
    writer=cv2.VideoWriter(str(output/f"{seq}_ellipse.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
    if not writer.isOpened():raise RuntimeError("VideoWriter could not open output")
    hist_old=None;scene=0;t0=time.perf_counter()
    try:
        for f in range(n):
            img=data.image(seq,f)
            small=cv2.resize(img,(160,90));hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
            hist=cv2.calcHist([hsv],[0,1],None,[16,16],[0,180,0,256]);cv2.normalize(hist,hist)
            cut=hist_old is not None and cv2.compareHist(hist_old,hist,cv2.HISTCMP_BHATTACHARYYA)>.65
            hist_old=hist
            if cut:
                scene+=1;tracker.reset();ball=BallTrajectory(config["ball_max_prediction_gap"]);roles.clear()
            boxes=byframe[f];people=boxes[boxes[:,5]!=3].copy()
            original_classes=people[:,5].copy()
            people[:,5]=0 # one tracking category for people; roles are observations, not new identities
            tracks=tracker.update(Boxes(people,(h,w)).numpy(),img)
            objects=[]
            for tr in tracks:
                x1,y1,x2,y2,tid,confidence,_,index=tr
                tid=scene*100000+int(tid);idx=int(index)
                if not 0<=idx<len(people):raise RuntimeError("Tracker detection index out of bounds")
                observed_class=int(original_classes[idx]);roles[tid][observed_class]+=float(confidence)
                role=NAMES[int(roles[tid].argmax())]
                others=np.delete(people,idx,axis=0)[:,:4]
                feat=jersey_feature(img,[x1,y1,x2,y2],others) if role=="player" else None
                affiliation,certainty=team.predict(feat,tid,float(confidence)) if role=="player" else (-1,0.)
                row=dict(frame=f,timestamp_s=f/fps,scene_id=scene,cls=role,observed_cls=NAMES[observed_class],
                         track_id=tid,team=affiliation,team_conf=certainty,conf=float(confidence),
                         x1=float(x1),y1=float(y1),x2=float(x2),y2=float(y2),source="observed")
                objects.append(row);output_rows.append(row)
            bb,state,confidence=ball.update(boxes[boxes[:,5]==3],thresholds["ball"])
            draw_ball=[]
            if bb is not None:
                row=dict(frame=f,timestamp_s=f/fps,scene_id=scene,cls="ball",track_id=1,team=-1,conf=confidence,
                         x1=float(bb[0]),y1=float(bb[1]),x2=float(bb[2]),y2=float(bb[3]),source=state)
                draw_ball=[row];ball_rows.append(row)
            else:
                ball_rows.append(dict(frame=f,timestamp_s=f/fps,scene_id=scene,cls="ball",track_id=1,team=-1,
                                      conf=None,x1=None,y1=None,x2=None,y2=None,source="missing"))
            writer.write(draw_overlay(img.copy(),objects,draw_ball,f))
            if (f+1)%100==0 or f+1==n:print(f'{seq}: tracking/render {f+1}/{n} frames',flush=True)
    finally:writer.release()
    pred=pd.DataFrame(output_rows,columns=["frame","timestamp_s","scene_id","cls","observed_cls","track_id","team","team_conf","conf","x1","y1","x2","y2","source"])
    pred.to_csv(output/f"{seq}_people.csv",index=False)
    pd.DataFrame(ball_rows).to_csv(output/f"{seq}_ball_trajectory.csv",index=False)
    result=dict(seq=seq,frames=n,fps_video=fps,detect_seconds=detect_seconds,postprocess_encode_seconds=time.perf_counter()-t0,
                team_warmup_features=len(features),team_fit_ok=team.ok,scene_resets=scene,
                mode="offline two-pass; first-100-frame team warmup; no future ball interpolation",
                tracking_metric_scope="custom player+goalkeeper IoU50 MOT subset; not official SoccerNet leaderboard")
    result.update(tracking_metrics(pred,data.gt(seq),n))
    return result
