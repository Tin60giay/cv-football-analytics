"""Sports-ReID tracklet refinement, inspired by GTA-Link (MIT) and SoccerNet GSR.

Offline: uses later observations within a clip. Never reads GT or invents detections.
See vendor/GTA_LINK_LICENSE.txt and references/upstream_manifest.json for attribution.
"""
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np
import pandas as pd


class SportsEncoder:
    """OSNet architecture from MIT Torchreid + official Deep-EIoU SportsMOT weights."""
    def __init__(self,weights,device='cuda:0',batch=32):
        import torch
        from .vendor.osnet import osnet_x1_0
        self.torch=torch;self.device=torch.device(device);self.batch=batch
        state=torch.load(weights,map_location='cpu',weights_only=True)
        state=state.get('state_dict',state)
        state={k.removeprefix('module.'):v for k,v in state.items()}
        self.model=osnet_x1_0(num_classes=state['classifier.weight'].shape[0],pretrained=False)
        self.model.load_state_dict(state,strict=True);self.model.eval().to(self.device)
        self.metadata=dict(weights_sha256=hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
                           architecture='osnet_x1_0',training_domain='SportsMOT, per upstream authors',input_hw=[256,128])

    def encode(self,crops):
        torch=self.torch;output=[]
        with torch.inference_mode():
            for start in range(0,len(crops),self.batch):
                batch=[]
                for crop in crops[start:start+self.batch]:
                    # Torchreid evaluation uses RGB, H256 x W128, ImageNet normalization.
                    rgb=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)
                    rgb=cv2.resize(rgb,(128,256),interpolation=cv2.INTER_LINEAR).astype(np.float32)/255.
                    rgb=(rgb-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
                    batch.append(rgb.transpose(2,0,1))
                tensor=torch.from_numpy(np.ascontiguousarray(batch)).to(self.device)
                vectors=self.model(tensor).float()
                vectors=torch.nn.functional.normalize(vectors,dim=1)
                output.append(vectors.cpu().numpy())
        return np.concatenate(output) if output else np.empty((0,512),np.float32)


def tracklet_features(data,seq,people,encoder,cache,samples=12):
    """Cache sparse, temporally spread clean crops; no GT used to choose samples."""
    from .pipeline import jersey_feature
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    signature=dict(encoder=encoder.metadata,samples=samples,algorithm_version=1)
    key=hashlib.sha256(people.to_csv(index=False).encode()+json.dumps(signature,sort_keys=True).encode()).hexdigest()[:16]
    path=cache/f'{seq}_{key}.npz'
    if path.exists():
        loaded=np.load(path,allow_pickle=False)
        return loaded['row_indices'],loaded['embeddings'],loaded['jerseys']
    byframe=dict(tuple(people.groupby('frame')));selected=[]
    for tid,group in people.groupby('track_id'):
        group=group.sort_values('frame')
        # Prefer high confidence and avoid sampling dozens of near-identical frames.
        positions=np.linspace(0,len(group)-1,min(len(group),samples*3),dtype=int)
        for position in positions:selected.append(group.index[position])
    byrequested={}
    for idx in sorted(set(selected)):byrequested.setdefault(int(people.loc[idx,'frame']),[]).append(idx)
    crops=[];indices=[];jerseys=[];qualities=[]
    for frame,indices_at_frame in byrequested.items():
        img=data.image(seq,frame);h,w=img.shape[:2]
        detections=byframe[frame];boxes=detections[['x1','y1','x2','y2']].to_numpy()
        for idx in indices_at_frame:
            row=people.loc[idx];x1,y1,x2,y2=map(int,[row.x1,row.y1,row.x2,row.y2])
            x1=max(0,x1);y1=max(0,y1);x2=min(w,x2);y2=min(h,y2)
            crop=img[y1:y2,x1:x2]
            if crop.shape[0]<24 or crop.shape[1]<8:continue
            own=np.flatnonzero(detections.index.to_numpy()==idx)[0]
            feature=jersey_feature(img,[x1,y1,x2,y2],np.delete(boxes,own,axis=0))
            quality=float(row.conf)+(1. if feature is not None else 0.)
            indices.append(idx);crops.append(crop.copy());qualities.append(quality)
            jerseys.append(feature if feature is not None else np.full(6,np.nan))
    # Retain a bounded number per native track, spread over its temporal range.
    chosen=[]
    for tid,group in people.loc[indices].groupby('track_id'):
        positions=[j for j,idx in enumerate(indices) if idx in set(group.index)]
        positions.sort(key=lambda j:int(people.loc[indices[j],'frame']))
        for chunk in np.array_split(positions,min(samples,len(positions))):
            chosen.append(max(chunk,key=lambda j:qualities[j]))
    indices=np.asarray(indices)[chosen];jerseys=np.asarray(jerseys)[chosen]
    vectors=encoder.encode([crops[j] for j in chosen])
    np.savez_compressed(path,row_indices=indices,embeddings=vectors,jerseys=jerseys)
    return indices,vectors,jerseys


def connect_tracklets(people,indices,embeddings,max_cosine_distance=.2,max_gap=100,spatial_factor=.12):
    """GTA-style averaged appearance association with time/space/role constraints.

    Detection rows and coordinates remain unchanged. IDs are merged only when
    there are no shared frames. A full log makes every identity merge reviewable.
    """
    out=people.copy();out['track_id_raw']=out.track_id
    features={int(idx):vec for idx,vec in zip(indices,embeddings)}
    tracks={}
    for tid,g in out.groupby('track_id'):
        g=g.sort_values('frame');vectors=[features[int(i)] for i in g.index if int(i) in features]
        if not vectors:continue
        tracks[int(tid)]=dict(rows=g,members=[int(tid)],features=np.array(vectors),
                              role=g.cls.mode().iloc[0],scene=int(g.scene_id.iloc[0]))
    width=max(float(out.x2.max()),1);height=max(float(out.y2.max()),1);log=[]
    while True:
        best=None;ids=sorted(tracks)
        for ai,a in enumerate(ids):
            ta=tracks[a];ga=ta['rows']
            if len(ga)<3:continue
            for b in ids[ai+1:]:
                tb=tracks[b];gb=tb['rows']
                if len(gb)<3 or ta['role']!=tb['role'] or ta['scene']!=tb['scene']:continue
                if set(ga.frame)&set(gb.frame):continue
                # Averaged pairwise cosine distance is the GTA connector's appearance cue.
                distance=float(1-np.mean(ta['features']@tb['features'].T))
                if distance>=max_cosine_distance:continue
                joined=pd.concat([ga.assign(owner=a),gb.assign(owner=b)]).sort_values('frame')
                rows=joined.to_dict('records');valid=True;transitions=0
                for previous,current in zip(rows,rows[1:]):
                    if previous['owner']==current['owner']:continue
                    transitions+=1;gap=current['frame']-previous['frame']
                    p=np.array([(previous['x1']+previous['x2'])/2,previous['y2']])
                    c=np.array([(current['x1']+current['x2'])/2,current['y2']])
                    if gap>max_gap or np.any(np.abs(c-p)>np.array([width,height])*spatial_factor):valid=False;break
                if not valid or not transitions:continue
                candidate=(distance,a,b)
                if best is None or candidate<best:best=candidate
        if best is None:break
        distance,a,b=best;ta,tb=tracks[a],tracks.pop(b)
        log.append(dict(into=a,from_ids=tb['members'],cosine_distance=distance))
        ta['rows']=pd.concat([ta['rows'],tb['rows']]).sort_values('frame')
        ta['members']+=tb['members'];ta['features']=np.concatenate([ta['features'],tb['features']])
    mapping={member:tid for tid,tr in tracks.items() for member in tr['members']}
    out['track_id']=out.track_id.map(lambda tid:mapping.get(int(tid),int(tid)))
    if out.duplicated(['frame','track_id']).any():raise RuntimeError('Refinement created simultaneous duplicate IDs')
    return out,log


def aggregate_teams(people,indices,jerseys):
    """Use clean track-level jersey evidence; goalkeeper colors remain separate.

    Adapted conceptually from SoccerNet GSR tracklet-level team aggregation.
    Unknown is preserved when two clusters cannot be separated confidently.
    """
    from .pipeline import TeamEstimator
    out=people.copy();feature_by_row={int(i):v for i,v in zip(indices,jerseys)
                                     if np.isfinite(v).all() and out.loc[int(i),'cls']=='player'}
    estimator=TeamEstimator(list(feature_by_row.values()),42)
    out['team_before_refinement']=out.team
    out['team_source']='unresolved'
    for tid,group in out[out.cls=='player'].groupby('track_id'):
        valid=[i for i in group.index if int(i) in feature_by_row]
        for index in valid:
            estimator.predict(feature_by_row[int(index)],int(tid),float(out.loc[index,'conf']))
        team,certainty=estimator.predict(None,int(tid),1.)
        if team>=0 and certainty>=.8 and len(valid)>=3:
            out.loc[group.index,'team']=team;out.loc[group.index,'team_conf']=certainty
            out.loc[group.index,'team_source']='offline_clean_tracklet_votes'
        else:out.loc[group.index,'team_source']='original_temporal_votes'
    return out
