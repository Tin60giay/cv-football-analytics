"""End-to-End Realtime & Near-Realtime Benchmark on local GPU + 7-clip accuracy audit.

Run from project root:
    .venv\\Scripts\\python.exe experiments\\realtime_bench\\benchmark.py

Outputs written to outputs/realtime_bench/:
- fps_latency.csv
- accuracy_modes.csv
- homography_modes.csv
- report.md
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

os.environ.update(
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
)

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT / "experiments/v8_screen"),
    str(ROOT / "experiments/v8_colab/qa"),
    str(ROOT / "references/upstream/sn-gamestate/plugins/calibration"),
]

import cv2
import motmetrics as mm
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.utils.gmc import GMC

from cvfootball.data import NAMES, SoccerData
from cvfootball.offline_refinement import SportsEncoder, aggregate_teams
from cvfootball.pipeline import TeamEstimator, iou, jersey_feature, mot_iou_matrix
from screen import BOX, team_votes
import refine_tracklets as gta
from Tracklet import Tracklet

from nbjw_calib.model.cls_hrnet import get_cls_net
from nbjw_calib.model.cls_hrnet_l import get_cls_net as get_lines
from nbjw_calib.utils.utils_calib import keypoint_aux_world_coords_2D, keypoint_world_coords_2D
from nbjw_calib.utils.utils_heatmap import (
    complete_keypoints,
    coords_to_dict,
    get_keypoints_from_heatmap_batch_maxpool as peaks,
    get_keypoints_from_heatmap_batch_maxpool_l as ends,
)

torch.set_num_threads(1)
cv2.setNumThreads(1)

OUT = ROOT / "outputs/realtime_bench"
OUT.mkdir(parents=True, exist_ok=True)
ABL = ROOT / "outputs/ablation7"
TAC = ROOT / "outputs/tactics4"
CLIPS = [151, 157, 163, 170, 136, 139, 145]
CAL_FRAMES = [*range(0, 750, 5), 749]

WORLD = np.array(keypoint_world_coords_2D + keypoint_aux_world_coords_2D) + [52.5, 34]
GRID = np.float64([[x, y] for y in (230, 330, 430) for x in (120, 480, 840)])


# Match ablation7/study.py exact GTA-Link cosine distance override
def _gta_distance(i, j, a, b):
    if i != j and not set(a.times).isdisjoint(b.times):
        return 1.0

    def mean_unit(t):
        if getattr(t, "_n", 0) != len(t.features):
            v = np.asarray(t.features, dtype=np.float64)
            t._unitmean = (v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-12)).mean(0)
            t._n = len(v)
        return t._unitmean

    return 1.0 - mean_unit(a) @ mean_unit(b)


gta.get_distance = _gta_distance


def _project(h, xy):
    return cv2.perspectiveTransform(np.float64(xy).reshape(1, -1, 2), h)[0]


def _sane(p):
    a = p.reshape(3, 3, 2)
    dx = np.diff(a[:, :, 0], axis=1)
    dy = np.diff(a[:, :, 1], axis=0)
    return (
        np.isfinite(a).all()
        and dx.min() > 2
        and dx.max() < 50
        and dy.min() > 1
        and dy.max() < 75
        and -6 < a[1, 1, 0] < 111
        and -10 < a[1, 1, 1] < 78
        and np.ptp(a[1, :, 1]) < 32
        and dx.max() < dx.min() * 4
    )


def _fit_kp(k):
    ids = [i for i in k if i not in (12, 15, 16, 19)]
    if len(ids) < 5:
        return None
    src = WORLD[np.array(ids) - 1]
    dst = np.float64([[k[i]["x"], k[i]["y"]] for i in ids])
    h, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6)
    if h is None or abs(np.linalg.det(h)) < 1e-9:
        return None
    ok = mask.ravel().astype(bool)
    if ok.sum() < max(5, len(ids) * 0.55) or cv2.contourArea(cv2.convexHull(dst[ok].astype("f"))) < 3200:
        return None
    p = _project(np.linalg.inv(h), GRID)
    if not _sane(p):
        return None
    err = np.linalg.norm(_project(h, src[ok]) - dst[ok], axis=1)
    return p, int(ok.sum()), float(np.median(err))


def _load_nbjw():
    cfg_path = ROOT / "references/upstream/sn-gamestate/sn_gamestate/configs/modules/pitch/nbjw_calib.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    m_kp = get_cls_net(cfg["cfg"])
    m_kp.load_state_dict(torch.load(ROOT / "weights/SV_kp", map_location="cpu", weights_only=True))
    m_kp.eval().cuda().half()
    m_ln = get_lines(cfg["cfg_l"])
    m_ln.load_state_dict(torch.load(ROOT / "weights/SV_lines", map_location="cpu", weights_only=True))
    m_ln.eval().cuda().half()
    return m_kp, m_ln


def _preload_jpeg_bytes(clip_id: int, start: int, end: int) -> list[bytes]:
    with zipfile.ZipFile(ROOT / "colab_upload/V8/soccer_v8.zip") as z:
        idx = {Path(x).stem: x for x in z.namelist() if x.endswith(".jpg") and "/train/" not in x}
        return [z.read(idx[f"SNMOT-{clip_id}_{f:04d}"]) for f in range(start, end)]


def _make_botsort(with_reid: bool) -> BOTSORT:
    cfg = yaml.safe_load((ROOT / "configs/botsort_local.yaml").read_text())
    cfg.update(with_reid=with_reid, occ_iou_thresh=0.5, occ_sim_thresh=0.7, occ_buffer_frames=24)
    tr = BOTSORT(SimpleNamespace(**cfg))
    if with_reid:
        tr.encoder = lambda vec, xywh: vec.copy()
    return tr


# =========================================================================
# PART A: End-to-End Hardware Latency & FPS Benchmark (SNMOT-151, RTX 4060)
# =========================================================================
@torch.inference_mode()
def benchmark_fps() -> pd.DataFrame:
    print("\n=== PART A: Hardware FPS & Latency Benchmark (SNMOT-151, 1920x1080, FP16) ===", flush=True)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Device: {gpu_name}", flush=True)
    jpegs = _preload_jpeg_bytes(151, 130, 300)  # 20 warm-up + 150 timed live-play frames
    n_warmup = 20

    configs = [
        dict(name="V8_Online_Full", weights=str(ROOT / "assets/models/V8_game8_20e.pt"), imgsz=1280, reid=True, calib_stride=5),
        dict(name="V8_Online_NoReID", weights=str(ROOT / "assets/models/V8_game8_20e.pt"), imgsz=1280, reid=False, calib_stride=10),
        dict(name="V7_Online_ReID", weights=str(ROOT / "assets/models/detector_best34.pt"), imgsz=1280, reid=True, calib_stride=5),
        dict(name="V7_Online_Fast960", weights=str(ROOT / "assets/models/detector_best34.pt"), imgsz=960, reid=False, calib_stride=10),
    ]

    m_kp, m_ln = _load_nbjw()
    osnet = SportsEncoder(str(ROOT / "assets/models/osnet_sportsmot_state.pt"), device="cuda:0", batch=32)

    rows = []
    for cfg in configs:
        yolo = YOLO(cfg["weights"])
        tr = _make_botsort(with_reid=cfg["reid"])
        gmc = GMC(method="sparseOptFlow", downscale=2)
        warmup_feats = []
        team_est = None
        last_H = None
        kp_runs = 0
        ln_fallbacks = 0
        timings = {
            "decode_ms": [],
            "yolo_ms": [],
            "gmc_ms": [],
            "reid_jersey_ms": [],
            "track_team_ms": [],
            "calib_ms": [],
            "compute_ms": [],
            "e2e_ms": [],
        }

        for idx, buf in enumerate(jpegs):
            timed = idx >= n_warmup
            t_start = time.perf_counter()

            # 1. Decode JPEG -> 1920x1080 BGR
            t0 = time.perf_counter()
            frame = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
            t_decode = (time.perf_counter() - t0) * 1000.0

            # 2. Single-detector YOLO FP16 (players + GK + referee + ball)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = yolo.predict(
                frame,
                device=0,
                half=True,
                imgsz=cfg["imgsz"],
                conf=0.12,
                iou=0.7,
                verbose=False,
            )[0]
            boxes_np = res.boxes.data.cpu().numpy()
            torch.cuda.synchronize()
            t_yolo = (time.perf_counter() - t0) * 1000.0

            # Split people (conf >= 0.25) vs ball (top-1 conf >= 0.12)
            if len(boxes_np):
                cls_col = boxes_np[:, 5].astype(int)
                people = boxes_np[(cls_col != 3) & (boxes_np[:, 4] >= 0.25)]
                balls = boxes_np[cls_col == 3]
                _top_ball = balls[np.argmax(balls[:, 4])] if len(balls) else None
            else:
                people = np.empty((0, 6), dtype=np.float32)

            # 3. Camera Motion Compensation (sparseOptFlow)
            t0 = time.perf_counter()
            warp = gmc.apply(frame, people[:, :5] if len(people) else None)
            t_gmc = (time.perf_counter() - t0) * 1000.0

            # 4. OSNet ReID + Jersey color feature extraction
            t0 = time.perf_counter()
            feats_j = []
            crops = []
            for j in range(len(people)):
                bx = people[j, :4]
                others = np.delete(people[:, :4], j, axis=0) if len(people) > 1 else np.empty((0, 4))
                jf = jersey_feature(frame, bx, others)
                feats_j.append(jf)
                if not timed and jf is not None and int(people[j, 5]) == 0:
                    warmup_feats.append(jf)
                if cfg["reid"]:
                    x1, y1, x2, y2 = bx
                    crop = frame[max(0, int(y1)):max(1, int(y2)), max(0, int(x1)):max(1, int(x2))]
                    if crop.size == 0:
                        crop = np.zeros((256, 128, 3), dtype=np.uint8)
                    crops.append(cv2.resize(crop, (128, 256)))
            if cfg["reid"] and crops:
                with torch.autocast("cuda", dtype=torch.float16):
                    vecs = osnet.encode(crops)
                torch.cuda.synchronize()
            else:
                vecs = None
            t_reid = (time.perf_counter() - t0) * 1000.0

            # 5. BoT-SORT tracking + causal team assignment
            t0 = time.perf_counter()
            tr.gmc.apply = lambda *args, _w=warp: _w
            if len(people):
                bx_in = people[:, :6].copy()
                bx_in[:, 5] = 0
                hits = tr.update(Boxes(bx_in, (1080, 1920)).numpy(), np.empty(1), feats=vecs if cfg["reid"] else None)
            else:
                hits = []
            if team_est is not None:
                for h in hits:
                    tid = int(h[4])
                    j = int(h[-1])
                    if int(people[j, 5]) == 0:
                        team_est.predict(feats_j[j], tid, float(people[j, 4]))
            t_track = (time.perf_counter() - t0) * 1000.0

            # Fit causal TeamEstimator once at end of warm-up
            if idx == n_warmup - 1:
                team_est = TeamEstimator(warmup_feats, 42)

            # 6. NBJW calibration every stride frames (SV_lines fallback only if SV_kp fails) + GMC propagation
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if (idx % cfg["calib_stride"] == 0) or (last_H is None):
                small = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_LINEAR)
                rgb = small[:, :, ::-1].copy()
                x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).cuda().half() / 255.0
                h_kp = m_kp(x)[:, :-1].float()
                kp_d = coords_to_dict(peaks(h_kp), 0.1449)
                fit_res = _fit_kp(kp_d[0])
                if timed:
                    kp_runs += 1
                if fit_res is None:
                    h_ln = m_ln(x)[:, :-1].float()
                    ln_d = coords_to_dict(ends(h_ln), 0.2983)
                    ext = complete_keypoints(kp_d, ln_d, 960, 540)
                    fit_res = _fit_kp(ext[0])
                    if timed:
                        ln_fallbacks += 1
                if fit_res is not None:
                    last_H = cv2.findHomography(GRID, fit_res[0], 0)[0]
                torch.cuda.synchronize()
            elif last_H is not None and warp is not None:
                # Propagate homography to current frame using scaled 960x540 GMC
                w_half = np.eye(3, dtype=np.float64)
                w_half[:2] = warp
                w_half[:2, 2] *= 0.5
                try:
                    last_H = last_H @ np.linalg.inv(w_half)
                except np.linalg.LinAlgError:
                    pass
            t_calib = (time.perf_counter() - t0) * 1000.0

            t_e2e = (time.perf_counter() - t_start) * 1000.0
            t_comp = t_yolo + t_gmc + t_reid + t_track + t_calib
            if timed:
                timings["decode_ms"].append(t_decode)
                timings["yolo_ms"].append(t_yolo)
                timings["gmc_ms"].append(t_gmc)
                timings["reid_jersey_ms"].append(t_reid)
                timings["track_team_ms"].append(t_track)
                timings["calib_ms"].append(t_calib)
                timings["compute_ms"].append(t_comp)
                timings["e2e_ms"].append(t_e2e)

        comp_mean = float(np.mean(timings["compute_ms"]))
        e2e_mean = float(np.mean(timings["e2e_ms"]))
        row = dict(
            config=cfg["name"],
            detector="V8_YOLO26m" if "V8" in cfg["name"] else "V7_YOLO11s",
            imgsz=cfg["imgsz"],
            with_reid=cfg["reid"],
            calib_stride=cfg["calib_stride"],
            decode_ms=round(float(np.mean(timings["decode_ms"])), 2),
            yolo_ms=round(float(np.mean(timings["yolo_ms"])), 2),
            gmc_ms=round(float(np.mean(timings["gmc_ms"])), 2),
            reid_jersey_ms=round(float(np.mean(timings["reid_jersey_ms"])), 2),
            track_team_ms=round(float(np.mean(timings["track_team_ms"])), 2),
            calib_ms=round(float(np.mean(timings["calib_ms"])), 2),
            compute_mean_ms=round(comp_mean, 2),
            e2e_mean_ms=round(e2e_mean, 2),
            e2e_p50_ms=round(float(np.percentile(timings["e2e_ms"], 50)), 2),
            e2e_p95_ms=round(float(np.percentile(timings["e2e_ms"], 95)), 2),
            compute_fps=round(1000.0 / comp_mean, 2),
            e2e_fps=round(1000.0 / e2e_mean, 2),
            meets_25fps_compute=(1000.0 / comp_mean) >= 25.0,
            meets_25fps_e2e=(1000.0 / e2e_mean) >= 25.0,
            kp_runs=kp_runs,
            ln_fallbacks=ln_fallbacks,
        )
        rows.append(row)
        print(
            f"  {row['config']:18s} | yolo={row['yolo_ms']:5.1f} gmc={row['gmc_ms']:4.1f} "
            f"reid={row['reid_jersey_ms']:5.1f} trk={row['track_team_ms']:4.1f} cal={row['calib_ms']:5.1f} "
            f"| comp={row['compute_mean_ms']:5.1f}ms ({row['compute_fps']:5.1f} FPS) "
            f"| e2e={row['e2e_mean_ms']:5.1f}ms ({row['e2e_fps']:5.1f} FPS, p95={row['e2e_p95_ms']:5.1f}ms)",
            flush=True,
        )
        del yolo, tr, gmc
        gc.collect()
        torch.cuda.empty_cache()

    del m_kp, m_ln, osnet
    gc.collect()
    torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fps_latency.csv", index=False)
    return df


# =========================================================================
# PART B: Causal 0s vs Near-Realtime 2.0s Window vs Offline 30s Accuracy
# =========================================================================
def _read_cache(folder: Path, tag: str) -> list[np.ndarray]:
    data = []
    for i in range(0, 750, 50):
        with np.load(folder / f"{i}.npz") as z:
            data.extend(z[f"{tag}_{f}"] for f in range(i, i + 50))
    return data


def _truth(ds: SoccerData, n: int):
    g = ds.gt(f"SNMOT-{n}")
    g = g[g.cls.isin(["player", "goalkeeper"])].sort_values("frame", kind="stable").copy()
    g["side"] = g.team.map({"left": 0, "right": 1}).fillna(-5)
    garray = g[["gt_id", "x", "y", "w", "h", *BOX, "side"]].to_numpy(float)
    ix = np.searchsorted(g.frame.values, np.arange(751))
    pl = g.cls.values == "player"
    return [(garray[a:b], pl[a:b]) for a, b in zip(ix, ix[1:])]


def _track_botsort(data, warps, with_reid: bool):
    tr = _make_botsort(with_reid=with_reid)
    rows = []
    feats = []
    emb = {}
    for f, a in enumerate(data):
        vec = a[:, 13:]
        tr.gmc.apply = lambda *args, _w=warps[f]: _w
        x = a[:, :6].copy()
        x[:, 5] = 0
        hits = tr.update(Boxes(x, (1080, 1920)).numpy(), np.empty(1), feats=vec if with_reid else None)
        for h in hits:
            tid = int(h[4])
            j = int(h[-1])
            b = h[:4]
            det = a[j]
            emb[tid, f] = vec[j]
            feats.append(det[7:13] if np.isfinite(det[7:13]).all() else None)
            rows.append((f, tid, NAMES[int(det[5])], float(det[4]), 0, int(det[6]), *b))
    p = pd.DataFrame(rows, columns=["frame", "track_id", "cls", "conf", "scene_id", "pitch"] + BOX)
    assert not p.duplicated(["frame", "track_id"]).any()
    return p, feats, emb


def _causal_teams(p: pd.DataFrame, feats: list) -> np.ndarray:
    """Strictly causal team assignment: fit KMeans once >=25 past player jersey features arrive."""
    team_est = None
    buf = []
    out_t = np.full(len(p), -1, dtype=int)
    cls_arr = p["cls"].to_numpy()
    tid_arr = p["track_id"].to_numpy(int)
    conf_arr = p["conf"].to_numpy(float)
    frame_arr = p["frame"].to_numpy(int)

    last_frame = -1
    for i in range(len(p)):
        f = frame_arr[i]
        if team_est is None and f != last_frame and len(buf) >= 25:
            team_est = TeamEstimator(buf, 42)
        last_frame = f
        ft = feats[i]
        if cls_arr[i] == "player":
            if ft is not None and team_est is None:
                buf.append(ft)
            if team_est is not None:
                tm, _ = team_est.predict(ft, int(tid_arr[i]), conf_arr[i])
                out_t[i] = tm
    return out_t


def _link_gta(p: pd.DataFrame, emb: dict) -> pd.DataFrame:
    """GTA-Link split/merge on provided DataFrame preserving original index alignment."""
    if p.empty:
        return p.copy()
    tracks = {}
    idx_map = {}
    for tid, a in p.groupby("track_id"):
        boxes = a[BOX].to_numpy(float)
        boxes[:, 2:] -= boxes[:, :2]
        for i, f, b in zip(a.index, a.frame, boxes):
            idx_map.setdefault((int(f), *b), []).append(i)
        tracks[tid] = Tracklet(
            tid,
            a.frame.tolist(),
            a.conf.tolist(),
            boxes.tolist(),
            [emb[tid, f].tolist() for f in a.frame],
        )
    dx, dy = gta.get_spatial_constraints(tracks, 1.0)
    tr = gta.split_tracklets(tracks, eps=0.7, max_k=3, min_samples=10, len_thres=100)
    dist = gta.get_distance_matrix(tr)
    merged = gta.merge_tracklets(tr, {}, dist, "clip", dx, dy, 0.4) if len(tr) else {}
    result = p.copy()
    result["track_id_raw"] = p.track_id
    offset = (max(merged) + 1) if merged else 0
    result["track_id"] = p.track_id + offset
    for tid, a in merged.items():
        for f, b in zip(a.times, a.bboxes):
            result.at[idx_map[int(f), *b].pop(0), "track_id"] = tid
    if result.duplicated(["frame", "track_id"]).any():
        raise ValueError("GTA overlap")
    return result


def _near_rt_sliding_window(p: pd.DataFrame, feats: list, emb: dict, causal_tm: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Strictly <= 2.0s (50 frames) max lookahead sliding window.

    Emits chunks of step=15 frames [t .. t+14] using window [max(0, t-125) .. min(750, t+50)).
    Every emitted frame sees at most 50 frames (2.00s) into the future.
    """
    step = 15
    lookback = 125
    lookahead = 50
    n_rows = len(p)
    out_tid = np.full(n_rows, -1, dtype=int)
    out_tm = causal_tm.copy()
    next_gid = 100000
    emitted_mask = np.zeros(n_rows, dtype=bool)
    frames = p["frame"].to_numpy(int)

    for t in range(0, 750, step):
        w_lo = max(0, t - lookback)
        w_hi = min(750, t + lookahead)
        e_hi = min(750, t + step)
        w_idx = np.flatnonzero((frames >= w_lo) & (frames < w_hi))
        if len(w_idx) == 0:
            continue
        w = p.iloc[w_idx].copy()
        w_linked = _link_gta(w, emb)

        # Stitch emitted slice track IDs to previously emitted global IDs using overlap [w_lo, t)
        hist_idx = w_idx[(frames[w_idx] < t) & emitted_mask[w_idx]]
        emit_mask_local = (w_linked["frame"].to_numpy(int) >= t) & (w_linked["frame"].to_numpy(int) < e_hi)
        emit_orig_idx = w_idx[emit_mask_local]
        if len(emit_orig_idx) == 0:
            continue

        local_tids_emit = sorted(set(w_linked["track_id"].to_numpy(int)[emit_mask_local].tolist()))
        gid_map: dict[int, int] = {}

        if len(hist_idx) > 0:
            # Build overlap count matrix between local_tids_emit and already-emitted gids in hist
            hist_w_tid = w_linked.loc[hist_idx, "track_id"].to_numpy(int)
            hist_gid = out_tid[hist_idx]
            active_emit_set = set(local_tids_emit)
            pairs_count: dict[tuple[int, int], int] = {}
            cand_gids = set()
            for wt, gid in zip(hist_w_tid, hist_gid):
                if wt in active_emit_set and gid >= 0:
                    pairs_count[(wt, int(gid))] = pairs_count.get((wt, int(gid)), 0) + 1
                    cand_gids.add(int(gid))
            if cand_gids:
                cand_gids_list = sorted(cand_gids)
                g_to_c = {g: c for c, g in enumerate(cand_gids_list)}
                l_to_r = {l: r for r, l in enumerate(local_tids_emit)}
                mat = np.zeros((len(local_tids_emit), len(cand_gids_list)), dtype=float)
                for (wt, gid), cnt in pairs_count.items():
                    mat[l_to_r[wt], g_to_c[gid]] = float(cnt)
                ri, ci = linear_sum_assignment(-mat)
                for r, c in zip(ri, ci):
                    if mat[r, c] >= 1.0:
                        gid_map[local_tids_emit[r]] = cand_gids_list[c]

        for wt in local_tids_emit:
            if wt not in gid_map:
                gid_map[wt] = next_gid
                next_gid += 1

        # Guarantee no duplicate (frame, track_id) inside emitted chunk
        for orig_i, wt in zip(emit_orig_idx, w_linked["track_id"].to_numpy(int)[emit_mask_local]):
            out_tid[orig_i] = gid_map[int(wt)]
            emitted_mask[orig_i] = True

        # Local team voting aligned against causal labels inside window
        w_feat_ids = [pos for pos, oi in enumerate(w_idx) if feats[oi] is not None]
        if len(w_feat_ids) >= 5:
            w_sub = w_linked.copy()
            w_sub["team"] = causal_tm[w_idx]
            w_sub["team_conf"] = np.where(causal_tm[w_idx] >= 0, 0.85, 0.0)
            w_sub_reset = w_sub.reset_index(drop=True)
            agg = aggregate_teams(w_sub_reset, w_feat_ids, [feats[w_idx[pos]] for pos in w_feat_ids])
            voted = team_votes(agg) if agg.team_before_refinement.isin([0, 1]).any() else agg
            v_tm = voted["team"].to_numpy(int)
            c_tm = causal_tm[w_idx]
            both = (v_tm >= 0) & (c_tm >= 0)
            if both.sum() >= 10:
                if (v_tm[both] != c_tm[both]).sum() > (v_tm[both] == c_tm[both]).sum():
                    v_tm = np.where(v_tm >= 0, 1 - v_tm, -1)
            for pos, oi in enumerate(w_idx):
                if emit_mask_local[pos] and v_tm[pos] >= 0:
                    out_tm[oi] = v_tm[pos]

    res = p.copy()
    res["track_id"] = out_tid
    # Resolve any rare duplicate (frame, track_id) safely
    if res.duplicated(["frame", "track_id"]).any():
        dup_idx = res.index[res.duplicated(["frame", "track_id"])]
        for di in dup_idx:
            res.at[di, "track_id"] = next_gid
            next_gid += 1
    return res, out_tm


def _evaluate(pred: pd.DataFrame, team_col: np.ndarray, gt):
    acc = mm.MOTAccumulator(auto_id=True)
    keep = pred["cls"].to_numpy() != "referee"
    pp = pred.loc[keep].copy()
    tm_keep = team_col[keep]
    p = pp[["track_id", *BOX]].to_numpy(float)
    pl = pp["cls"].to_numpy() == "player"
    cuts = np.searchsorted(pp["frame"].to_numpy(), np.arange(751))
    votes = []
    for f in range(750):
        idx = slice(cuts[f], cuts[f + 1])
        a = p[idx]
        tm_a = tm_keep[idx]
        b, bpl = gt[f]
        xy = a[:, 1:5].copy()
        xy[:, 2:] -= xy[:, :2]
        dist = mot_iou_matrix(b[:, 1:5], xy, max_iou=0.5)
        acc.update(b[:, 0].astype(int), a[:, 0].astype(int), dist)
        aa = a[pl[idx]]
        ta = tm_a[pl[idx]]
        bb = b[bpl]
        if not len(aa) or not len(bb):
            continue
        ov = iou(aa[:, 1:5], bb[:, 5:9])
        r, c = linear_sum_assignment(np.where(ov >= 0.5, -100 - ov, 0))
        ok = ov[r, c] >= 0.5
        votes.append(np.c_[ta[r[ok]], bb[c[ok], 9]])
    metrics = ["idf1", "mota", "num_switches", "num_fragmentations", "precision", "recall"]
    result = mm.metrics.create().compute(acc, metrics=metrics, name="all").iloc[0].to_dict()
    pairs = np.vstack(votes)
    v, y = pairs[:, 0], pairs[:, 1]
    result["team_acc"] = float(max((v == y).mean(), (v == 1 - y).mean()))
    result["coverage"] = float((v >= 0).mean())
    return result


def benchmark_accuracy() -> pd.DataFrame:
    print("\n=== PART B: Accuracy Audit (Online 0s vs Near-RT <=2.0s vs Offline 30s) ===", flush=True)
    ds = SoccerData(ROOT.parent)
    rows = []

    for tag in ["v8", "v7"]:
        for n in CLIPS:
            folder = ABL / str(n)
            data = _read_cache(folder, tag)
            warps = np.load(ABL / f"gmc{n}.npy")
            gt = _truth(ds, n)
            game = 9 if n > 150 else 8

            # 1. Online 0s No-ReID (BoT-SORT A + strictly causal TeamEstimator)
            p_a, feats_a, _ = _track_botsort(data, warps, with_reid=False)
            tm_a = _causal_teams(p_a, feats_a)
            m_a = _evaluate(p_a, tm_a, gt)
            rows.append(dict(model=tag, clip=n, game=game, mode="Online_0s_NoReID", lookahead_s=0.0, **m_a))

            # 2. Online 0s ReID (BoT-SORT B + strictly causal TeamEstimator)
            p_b, feats_b, emb_b = _track_botsort(data, warps, with_reid=True)
            tm_b = _causal_teams(p_b, feats_b)
            m_b = _evaluate(p_b, tm_b, gt)
            rows.append(dict(model=tag, clip=n, game=game, mode="Online_0s_ReID", lookahead_s=0.0, **m_b))

            # 3. Near-Realtime <= 2.0s Sliding Window (GTA-Link + local Team Voting stitched causally)
            p_nr, tm_nr = _near_rt_sliding_window(p_b, feats_b, emb_b, tm_b)
            m_nr = _evaluate(p_nr, tm_nr, gt)
            rows.append(dict(model=tag, clip=n, game=game, mode="NearRT_2s_Window", lookahead_s=2.0, **m_nr))

            # 4. Offline 30s C+V (full clip GTA-Link + Team Voting)
            p_off = _link_gta(p_b, emb_b)
            ids_off = [i for i, x in enumerate(feats_b) if x is not None]
            te_off = TeamEstimator([feats_b[i] for i in ids_off if p_b.frame.iat[i] % 5 == 0 and p_b.cls.iat[i] == "player"], 42)
            p_off[["team", "team_conf"]] = [
                te_off.predict(x, int(tid), c) if k == "player" else (-1, 0.0)
                for x, tid, c, k in zip(feats_b, p_off.track_id, p_off.conf, p_off.cls)
            ]
            # Mirror ablation7/study.py team seed (from base track p_b)
            p_b_tmp = p_b.copy()
            p_b_tmp[["team", "team_conf"]] = [
                te_off.predict(x, int(tid), c) if k == "player" else (-1, 0.0)
                for x, tid, c, k in zip(feats_b, p_b.track_id, p_b.conf, p_b.cls)
            ]
            p_off["team"] = p_b_tmp["team"].to_numpy()
            p_off["team_conf"] = p_b_tmp["team_conf"].to_numpy()
            agg = aggregate_teams(p_off, ids_off, [feats_b[i] for i in ids_off])
            voted = team_votes(agg) if agg.team_before_refinement.isin([0, 1]).any() else agg
            m_off = _evaluate(p_off, voted["team"].to_numpy(int), gt)
            rows.append(dict(model=tag, clip=n, game=game, mode="Offline_30s_CV", lookahead_s=30.0, **m_off))

            print(
                f"  {tag} {n} (G{game}) | 0s-NoR={m_a['idf1']*100:5.2f}% | 0s-ReID={m_b['idf1']*100:5.2f}% "
                f"| NearRT2s={m_nr['idf1']*100:5.2f}% | Off30s={m_off['idf1']*100:5.2f}% "
                f"(team 0s/2s/30s: {m_b['team_acc']*100:5.1f}/{m_nr['team_acc']*100:5.1f}/{m_off['team_acc']*100:5.1f}%)",
                flush=True,
            )

    ds.close()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "accuracy_modes.csv", index=False)
    return df


# =========================================================================
# PART C: Homography Temporal Regimes (Online 0s vs Near-RT <=2s vs Offline)
# =========================================================================
def _load_json(path: Path):
    return [{int(i): v for i, v in k.items()} for k in json.loads(path.read_text())]


def _grid_dist(a, b):
    return float(np.median(np.linalg.norm(a - b, axis=1)))


def benchmark_homography() -> pd.DataFrame:
    print("\n=== PART C: Homography Temporal Modes (7 clips, 5,250 frames) ===", flush=True)
    rows = []
    for s in CLIPS:
        kp = _load_json(TAC / f"{s}_SV_kp.json")
        ln = TAC / f"{s}_SV_lines.json"
        ext = complete_keypoints(kp, _load_json(ln), 960, 540) if ln.exists() else kp
        g = np.load(ABL / f"gmc{s}.npy").copy()
        g[:, :, 2] /= 2.0
        G = np.tile(np.eye(3), (750, 1, 1))
        for f in range(1, 750):
            G[f, :2] = g[f] @ G[f - 1]
        inv = np.linalg.inv(G)

        raw = {}
        for f, k, e in zip(CAL_FRAMES, kp, ext, strict=True):
            res = _fit_kp(k) or _fit_kp(e)
            if res is not None:
                raw[f] = cv2.findHomography(GRID, res[0], 0)[0] @ G[f]

        def at(t, f):
            return _project(raw[t] @ inv[f], GRID)

        # Offline reference from disk
        H_off = np.load(TAC / f"{s}_H.npy")

        # 1. Online 0s: past/current anchor consensus [f-20..f], forward-only GMC <= 15 frames
        good_on = {}
        for f in raw:
            past = [at(t, f) for t in raw if f - 20 <= t <= f]
            med = np.median(past, axis=0)
            grp = [x for x in past if _grid_dist(x, med) < 2.0]
            if len(grp) >= 2 and _grid_dist(at(f, f), med) < 2.0 and _sane(med):
                good_on[f] = cv2.findHomography(GRID, np.mean(grp, axis=0), 0)[0] @ G[f]
        H_on = np.full((750, 3, 3), np.nan)
        last_t = None
        for f in range(750):
            if f in good_on:
                last_t = f
            if last_t is not None and f - last_t <= 15:
                H_on[f] = good_on[last_t] @ inv[f]

        # 2. Near-RT <= 2.0s: +-10 anchor consensus + <=15 bidirectional bridge (max lookahead 25f = 1.0s)
        good_nr = {}
        for f in raw:
            near = [at(t, f) for t in raw if abs(f - t) <= 10]
            med = np.median(near, axis=0)
            grp = [x for x in near if _grid_dist(x, med) < 2.0]
            if len(grp) >= 2 and _grid_dist(at(f, f), med) < 2.0 and _sane(med):
                good_nr[f] = cv2.findHomography(GRID, np.mean(grp, axis=0), 0)[0] @ G[f]
        H_nr = np.full((750, 3, 3), np.nan)
        for f in good_nr:
            H_nr[f] = good_nr[f] @ inv[f]
        keys_nr = sorted(good_nr)
        for i, j in zip(keys_nr, keys_nr[1:]):
            if j - i > 15 or _grid_dist(_project(H_nr[i], GRID), _project(good_nr[j] @ inv[i], GRID)) > 3.0:
                continue
            for f in range(i + 1, j):
                a, b = [_project(good_nr[t] @ inv[f], GRID) for t in (i, j)]
                p = a + (b - a) * (f - i) / (j - i)
                if _sane(p):
                    H_nr[f] = cv2.findHomography(GRID, p, 0)[0]

        for mode, H_cur, la in [("Online_0s", H_on, 0.0), ("NearRT_2s", H_nr, 1.0), ("Offline_30s", H_off, 30.0)]:
            valid = np.isfinite(H_cur[:, 0, 0])
            off_valid = np.isfinite(H_off[:, 0, 0])
            both = valid & off_valid
            diffs = []
            for f in np.flatnonzero(both):
                diffs.append(_grid_dist(_project(H_cur[f], GRID), _project(H_off[f], GRID)))
            rows.append(
                dict(
                    clip=s,
                    mode=mode,
                    lookahead_s=la,
                    valid_frames=int(valid.sum()),
                    total_frames=750,
                    coverage=float(valid.sum() / 750.0),
                    med_diff_vs_offline_m=float(np.median(diffs)) if diffs else np.nan,
                    p95_diff_vs_offline_m=float(np.percentile(diffs, 95)) if diffs else np.nan,
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "homography_modes.csv", index=False)
    for mode in ["Online_0s", "NearRT_2s", "Offline_30s"]:
        sub = df[df["mode"] == mode]
        print(
            f"  {mode:12s} | valid={sub.valid_frames.sum():4d}/5250 ({sub.valid_frames.sum()/5250*100:5.2f}%) "
            f"| med diff vs Offline={sub.med_diff_vs_offline_m.median():.3f} m",
            flush=True,
        )
    return df


def write_report(fps_df: pd.DataFrame, acc_df: pd.DataFrame, homo_df: pd.DataFrame) -> None:
    gpu_name = torch.cuda.get_device_name(0)
    lines = [
        "# Benchmark Realtime & Near-Realtime · CV Football",
        "",
        f"Đo thực tế trên GPU local **{gpu_name}**, FP16, khung hình nguồn `1920×1080` (`SNMOT-151`, 20 khung warm-up + 150 khung đo sống = 6 giây ở 25 FPS). Một detector 4 lớp duy nhất bắt đồng thời người và bóng; không chạy song song Boxer.",
        "",
        "## 1. Tốc độ & độ trễ từng công đoạn (ngưỡng 25 FPS = 40,0 ms/khung)",
        "",
        "| Cấu hình | imgsz | ReID | NBJW stride | Decode (ms) | YOLO (ms) | GMC (ms) | ReID+áo (ms) | Track+đội (ms) | NBJW (ms) | Compute FPS | E2E FPS | p95 E2E (ms) | Đạt 25 FPS? |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in fps_df.itertuples(index=False):
        lines.append(
            f"| `{r.config}` | {r.imgsz} | {'Có' if r.with_reid else 'Không'} | {r.calib_stride} "
            f"| {r.decode_ms:.1f} | {r.yolo_ms:.1f} | {r.gmc_ms:.1f} | {r.reid_jersey_ms:.1f} "
            f"| {r.track_team_ms:.1f} | {r.calib_ms:.1f} | **{r.compute_fps:.1f}** | **{r.e2e_fps:.1f}** "
            f"| {r.e2e_p95_ms:.1f} | {'✅' if r.meets_25fps_e2e else '❌'} |"
        )

    lines += [
        "",
        "## 2. Độ chính xác theo độ trễ: Online 0s vs Near-Realtime ≤ 2,0s vs Offline 30s (7 clip)",
        "",
        "| Detector | Chế độ | Lookahead tối đa | IDF1 G9 | IDF1 G8 | MOTA G9 | MOTA G8 | IDSW G9 | IDSW G8 | Đúng đội G9 | Đúng đội G8 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, label in [("v8", "V8 · YOLO26m"), ("v7", "V7 · YOLO11s")]:
        for mode in ["Online_0s_NoReID", "Online_0s_ReID", "NearRT_2s_Window", "Offline_30s_CV"]:
            g9 = acc_df[(acc_df["model"] == tag) & (acc_df["mode"] == mode) & (acc_df["game"] == 9)]
            g8 = acc_df[(acc_df["model"] == tag) & (acc_df["mode"] == mode) & (acc_df["game"] == 8)]
            la = g9.lookahead_s.iloc[0]
            lines.append(
                f"| {label} | `{mode}` | {la:.1f} s "
                f"| {g9.idf1.mean()*100:.2f}% | {g8.idf1.mean()*100:.2f}% "
                f"| {g9.mota.mean()*100:.2f}% | {g8.mota.mean()*100:.2f}% "
                f"| {g9.num_switches.sum():.0f} | {g8.num_switches.sum():.0f} "
                f"| {g9.team_acc.mean()*100:.2f}% | {g8.team_acc.mean()*100:.2f}% |"
            )

    lines += [
        "",
        "## 3. Homography theo chế độ thời gian (5.250 khung / 7 clip)",
        "",
        "| Chế độ | Lookahead tối đa | Khung hợp lệ / 5.250 | Độ phủ | Lệch trung vị so Offline (m) | p95 lệch (m) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode in ["Online_0s", "NearRT_2s", "Offline_30s"]:
        sub = homo_df[homo_df["mode"] == mode]
        la = sub.lookahead_s.iloc[0]
        v = int(sub.valid_frames.sum())
        lines.append(
            f"| `{mode}` | {la:.1f} s | {v} | {v/5250*100:.2f}% "
            f"| {sub.med_diff_vs_offline_m.median():.3f} | {sub.p95_diff_vs_offline_m.median():.3f} |"
        )

    lines += [
        "",
        "## 4. Kết luận & giới hạn",
        "",
        "- Phép đo FPS thực hiện trên **1 máy laptop GPU duy nhất** với PyTorch/Ultralytics eager FP16 (chưa xuất TensorRT / ONNX / multi-stream).",
        "- Số liệu trên 7 clip đã xem (`G9`, `G8`) phục vụ đánh giá nội bộ về sự đánh đổi giữa độ trễ và độ chính xác. **Giữ mặc định offline `V8 + C+V`** theo quyết định dự án.",
        "- Chế độ `NearRT_2s_Window` dùng cửa sổ trượt với độ trễ nhìn trước tối đa đúng `50` khung (`2,0 s` ở 25 FPS), nối lại ID qua vùng chồng lấp lịch sử.",
        "",
    ]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {OUT / 'report.md'}", flush=True)


if __name__ == "__main__":
    if "--report-only" in sys.argv:
        fps_df = pd.read_csv(OUT / "fps_latency.csv")
        acc_df = pd.read_csv(OUT / "accuracy_modes.csv")
        homo_df = pd.read_csv(OUT / "homography_modes.csv")
    else:
        fps_df = benchmark_fps()
        acc_df = benchmark_accuracy()
        homo_df = benchmark_homography()
    write_report(fps_df, acc_df, homo_df)
    print("\nDONE.", flush=True)
