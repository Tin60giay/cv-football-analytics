"""Read-only audit of saved detections against SoccerNet tracking annotations.

Writes diagnostic CSVs, not official MOT metrics. No model inference or training.
Run from the project root: py outputs/project_review_2026-10-12/audit_saved_predictions.py
"""
import configparser
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ROLES = ["player", "goalkeeper", "referee", "ball"]


def iou(a, b):
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(hi - lo, 0).prod(-1)
    aa = np.maximum(a[:, 2:] - a[:, :2], 0).prod(-1)
    bb = np.maximum(b[:, 2:] - b[:, :2], 0).prod(-1)
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


def read_gt(z, seq):
    pre = f"test/{seq}/"
    ini = configparser.ConfigParser()
    ini.read_string(z.read(pre + "gameinfo.ini").decode())
    meta = ini["Sequence"]
    si = configparser.ConfigParser()
    si.read_string(z.read(pre + "seqinfo.ini").decode())
    g = pd.read_csv(io.BytesIO(z.read(pre + "gt/gt.txt")), header=None).iloc[:, :6]
    g.columns = ["frame", "gt_id", "x", "y", "w", "h"]
    labels = {int(k.split("_")[1]): v.lower().partition(";")[0]
              for k, v in meta.items() if k.startswith("trackletid_")}
    g["cls"] = g.gt_id.map(lambda t: next((r for r in ["ball", "referee", "goalkeeper", "player"]
                                             if r in labels.get(t, "")), "other"))
    g["gt_team"] = g.gt_id.map(lambda t: "left" if "left" in labels.get(t, "")
                               else "right" if "right" in labels.get(t, "") else "")
    g["x1"], g["y1"] = g.x, g.y
    g["x2"], g["y2"] = g.x + g.w, g.y + g.h
    # CSV frame is zero-based; SoccerNet GT is one-based.
    g["frame"] -= 1
    return g, meta["gameid"], float(si["Sequence"]["frameRate"])


def main():
    summaries, role_rows, matched, suspicious_tracks, transitions = [], [], [], [], []
    boxcols = ["x1", "y1", "x2", "y2"]
    with zipfile.ZipFile(ROOT / "data/SoccerNet/tracking/test.zip") as z:
        for p in sorted((ROOT / "ket_qua_video/ket_qua_video").glob("*_boxes.csv")):
            seq = p.stem.removesuffix("_boxes")
            pred = pd.read_csv(p)
            gt, game, fps = read_gt(z, seq)
            video = ROOT / "ket_qua_video/ket_qua_video" / f"{seq}_demo.mp4"
            import cv2
            cap = cv2.VideoCapture(str(video))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            assert n > 0 and pred.frame.max() < n and gt.frame.max() < n
            pairs = []
            for role in ROLES:
                pp, gg = pred[pred.cls == role], gt[gt.cls == role]
                pframes = {f: d for f, d in pp.groupby("frame")}
                gframes = {f: d for f, d in gg.groupby("frame")}
                count = 0
                for f in sorted(pframes.keys() & gframes.keys()):
                    a, b = pframes[f], gframes[f]
                    scores = iou(a[boxcols].to_numpy(), b[boxcols].to_numpy())
                    # Maximize number of pairs at IoU >= .5, then their IoU.
                    cost = np.where(scores >= .5, -100 - scores, 0)
                    pi, gi = linear_sum_assignment(cost)
                    for j, k in zip(pi, gi):
                        if scores[j, k] < .5:
                            continue
                        pr, gr = a.iloc[j], b.iloc[k]
                        count += 1
                        pairs.append(dict(seq=seq, frame=int(f), seconds=round(f / fps, 3), cls=role,
                                          track_id=int(pr.track_id), gt_id=int(gr.gt_id),
                                          pred_team=int(pr.team), gt_team=gr.gt_team,
                                          conf=float(pr.conf), iou=float(scores[j, k])))
                role_rows.append(dict(seq=seq, game=game, cls=role, frames=n, pred_boxes=len(pp),
                                      gt_boxes=len(gg), matched_boxes=count,
                                      precision_iou50=count / max(len(pp), 1),
                                      recall_iou50=count / max(len(gg), 1),
                                      predicted_frame_pct=100 * pp.frame.nunique() / n,
                                      gt_annotated_frame_pct=100 * gg.frame.nunique() / n))
            m = pd.DataFrame(pairs)
            matched += pairs
            pl = m[(m.cls == "player") & m.gt_team.isin(["left", "right"])].copy()
            known = pl.pred_team.isin([0, 1])
            candidates = [{0: "left", 1: "right"}, {0: "right", 1: "left"}]
            mapping = max(candidates, key=lambda d: (pl.pred_team.map(d) == pl.gt_team).sum())
            correct = pl.pred_team.map(mapping) == pl.gt_team
            pl["team_correct"] = correct
            # Simple diagnostic: GT matches on consecutive frames only, not official IDSW.
            id_changes = team_changes = 0
            for gid, track in pl.groupby("gt_id"):
                track = track.sort_values("frame")
                prev = None
                for row in track.itertuples():
                    if prev is not None and row.frame == prev.frame + 1:
                        id_changed = row.track_id != prev.track_id
                        team_changed = row.pred_team != prev.pred_team
                        id_changes += id_changed
                        team_changes += team_changed
                        if id_changed or team_changed:
                            transitions.append(dict(seq=seq, frame=row.frame, seconds=row.seconds, gt_id=gid,
                                                    previous_id=prev.track_id, current_id=row.track_id,
                                                    previous_team=prev.pred_team, current_team=row.pred_team))
                    prev = row
            mixed = 0
            for tid, track in pl[pl.track_id >= 0].groupby("track_id"):
                counts = track.gt_team.value_counts()
                if len(counts) == 2 and counts.min() >= 5:
                    mixed += 1
                    suspicious_tracks.append(dict(seq=seq, track_id=tid,
                                                  left_matches=int(counts.get("left", 0)),
                                                  right_matches=int(counts.get("right", 0))))
            summaries.append(dict(seq=seq, game=game, frames=n,
                                  player_pred_ids=int(pred.loc[(pred.cls == "player") & (pred.track_id >= 0), "track_id"].nunique()),
                                  player_gt_ids=int(gt.loc[gt.cls == "player", "gt_id"].nunique()),
                                  team_mapping=str(mapping), player_matches=len(pl),
                                  team_accuracy_matched_with_unknown=correct.mean(),
                                  team_accuracy_matched_known=correct[known].mean(),
                                  unknown_team_pct=100 * (~known).mean(),
                                  consecutive_gt_id_changes=int(id_changes),
                                  consecutive_gt_team_changes=int(team_changes),
                                  pred_ids_matching_both_teams_at_least_5_frames=mixed))
    for name, rows in [("saved_prediction_audit.csv", summaries), ("role_diagnostics.csv", role_rows),
                       ("matched_boxes.csv", matched), ("mixed_team_tracks.csv", suspicious_tracks),
                       ("transition_candidates.csv", transitions)]:
        pd.DataFrame(rows).to_csv(OUT / name, index=False)
    (OUT / "method.json").write_text(json.dumps(dict(
        iou_threshold=.5, assignment="class-specific max-cardinality Hungarian matching per frame",
        team_mapping="best global permutation per clip; only matched player boxes",
        identity_changes="consecutive matched frames for same GT player; diagnostic, not official MOT IDSW",
        limitations=["Not HOTA, IDF1, AP or official IDSW", "Team accuracy conditional on a matched detection",
                     "Different output runs may be mixed; no checkpoint hash stored", "GT annotation is not visibility certainty"]
    ), indent=2), encoding="utf-8")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(pd.DataFrame(role_rows).to_string(index=False))


if __name__ == "__main__":
    main()
