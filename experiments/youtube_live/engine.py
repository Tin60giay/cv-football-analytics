"""Smooth ~25 FPS GPU football tracking engine with async NBJW and Freeze-Frame Inspector.

Features:
- Stride-2 YOLO + fast GMC(downscale=4) motion-warped odd frames -> smooth 25 FPS on RTX 4060 Laptop
- Asynchronous background NBJW calibration thread (never blocks video stream!)
- Exact un-interpolated Freeze-Frame Inspector (HD JPEG + real YOLO + exact NBJW pitch reprojection)
- 60-frame rolling buffer for YouTube-style pause and -1/+1 frame stepping
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT / "references/upstream/sn-gamestate/plugins/calibration"),
]

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import roi_align
import yaml
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.utils.gmc import GMC

from cvfootball.pipeline import iou
from nbjw_calib.model.cls_hrnet import get_cls_net
from nbjw_calib.model.cls_hrnet_l import get_cls_net as get_lines
from nbjw_calib.utils.utils_calib import keypoint_aux_world_coords_2D, keypoint_world_coords_2D
from nbjw_calib.utils.utils_heatmap import (
    complete_keypoints,
    coords_to_dict,
    get_keypoints_from_heatmap_batch_maxpool as peaks,
    get_keypoints_from_heatmap_batch_maxpool_l as ends,
)

WIDTH, HEIGHT = 1280, 720
PITCH_W, PITCH_H = 105.0, 68.0
HEAT_W, HEAT_H = 52, 34
CALIB_SCALE = 0.75  # 960/1280 = 540/720
HEAT_KERNEL = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0

WORLD = np.array(keypoint_world_coords_2D + keypoint_aux_world_coords_2D) + [52.5, 34.0]
GRID = np.float64([[x, y] for y in (230, 330, 430) for x in (120, 480, 840)])
def _resolve_v8_weights() -> Path:
    env_p = os.environ.get("CVFOOTBALL_V8_WEIGHTS")
    if env_p:
        return Path(env_p)
    local_p = ROOT / "assets/models/V8_game8_20e.pt"
    if local_p.exists():
        return local_p
    dl_p = Path.home() / "Downloads" / "V8_game8_20e.pt"
    if dl_p.exists():
        return dl_p
    return local_p


V7_WEIGHTS = ROOT / "assets/models/detector_best34.pt"
V8_WEIGHTS = _resolve_v8_weights()
V7_ENGINE = ROOT / "outputs/youtube_live/engines/v7_544x960_fp16.engine"
V8_ENGINE = ROOT / "outputs/youtube_live/engines/v8_736x1280_fp16.engine"
OSNET_ENGINE = ROOT / "outputs/youtube_live/engines/osnet_sportsmot_fp16.engine"


def _build_pitch_markings() -> list[np.ndarray]:
    def box(x: float, y: float, w: float, h: float) -> list[list[float]]:
        return [[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]]

    def arc(cx: float, a0: float, a1: float, n: int = 36) -> np.ndarray:
        t = np.linspace(a0, a1, n)
        return np.c_[cx + 9.15 * np.cos(t), 34.0 + 9.15 * np.sin(t)]

    lines: list[np.ndarray] = [
        np.array(box(0.0, 0.0, PITCH_W, PITCH_H), dtype=np.float64),
        np.array([[52.5, 0.0], [52.5, PITCH_H]], dtype=np.float64),
        arc(52.5, 0.0, 2.0 * np.pi, 48),
    ]
    for x, sign in ((0.0, 1.0), (PITCH_W, -1.0)):
        lines.append(np.array(box(x, 13.84, sign * 16.5, 40.32), dtype=np.float64))
        lines.append(np.array(box(x, 24.84, sign * 5.5, 18.32), dtype=np.float64))
        ang = 0.0 if sign > 0 else np.pi
        lines.append(arc(x + sign * 11.0, ang - 0.925, ang + 0.925, 24))
    return lines


PITCH_MARKINGS_M = _build_pitch_markings()


def _project(h: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.float64(xy).reshape(1, -1, 2), h)[0]


def _sane(p: np.ndarray) -> bool:
    a = p.reshape(3, 3, 2)
    dx = np.diff(a[:, :, 0], axis=1)
    dy = np.diff(a[:, :, 1], axis=0)
    return bool(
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


def _fit_kp(k: dict) -> tuple[np.ndarray, int, float] | None:
    ids = [i for i in k if i not in (12, 15, 16, 19)]
    if len(ids) < 5:
        return None
    src = WORLD[np.array(ids) - 1]
    dst = np.float64([[k[i]["x"], k[i]["y"]] for i in ids])
    h, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6)
    if h is None or abs(float(np.linalg.det(h))) < 1e-9:
        return None
    ok = mask.ravel().astype(bool)
    if ok.sum() < max(5, len(ids) * 0.55) or cv2.contourArea(cv2.convexHull(dst[ok].astype("f"))) < 3200:
        return None
    p = _project(np.linalg.inv(h), GRID)
    if not _sane(p):
        return None
    err = np.linalg.norm(_project(h, src[ok]) - dst[ok], axis=1)
    return p, int(ok.sum()), float(np.median(err))


def _clip_poly(poly: list[tuple[float, float]], a: float, b: float, c: float) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    if not poly:
        return out
    n = len(poly)
    for i in range(n):
        p1, p2 = poly[i], poly[(i + 1) % n]
        v1 = a * p1[0] + b * p1[1] + c
        v2 = a * p2[0] + b * p2[1] + c
        if v1 >= 0.0:
            out.append(p1)
        if (v1 >= 0.0) != (v2 >= 0.0):
            denom = v1 - v2
            if abs(denom) > 1e-12:
                t = v1 / denom
                out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
    return out


def _compute_fov_polygon(H: np.ndarray | None) -> list[list[float]]:
    if H is None or not np.isfinite(H).all() or abs(float(np.linalg.det(H))) < 1e-12:
        return []
    try:
        Hi = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return []
    w_sign = 0.0
    for su, sv in ((480.0, 400.0), (480.0, 300.0), (480.0, 500.0), (240.0, 400.0), (720.0, 400.0)):
        p = H @ np.array([su, sv, 1.0])
        if abs(float(p[2])) <= 1e-8:
            continue
        pt = p[:2] / p[2]
        s = float(np.sign(Hi[2, 0] * pt[0] + Hi[2, 1] * pt[1] + Hi[2, 2]))
        if s != 0.0:
            w_sign = s
            break
    if w_sign == 0.0:
        return []
    Hi = Hi * w_sign
    poly: list[tuple[float, float]] = [(0.0, 0.0), (PITCH_W, 0.0), (PITCH_W, PITCH_H), (0.0, PITCH_H)]
    planes = [
        (float(Hi[2, 0]), float(Hi[2, 1]), float(Hi[2, 2]) - 1e-4),
        (float(Hi[0, 0]), float(Hi[0, 1]), float(Hi[0, 2])),
        (float(960.0 * Hi[2, 0] - Hi[0, 0]), float(960.0 * Hi[2, 1] - Hi[0, 1]), float(960.0 * Hi[2, 2] - Hi[0, 2])),
        (float(Hi[1, 0]), float(Hi[1, 1]), float(Hi[1, 2])),
        (float(540.0 * Hi[2, 0] - Hi[1, 0]), float(540.0 * Hi[2, 1] - Hi[1, 1]), float(540.0 * Hi[2, 2] - Hi[1, 2])),
    ]
    for a, b, c in planes:
        poly = _clip_poly(poly, a, b, c)
        if not poly:
            return []
    return [[round(float(x), 1), round(float(y), 1)] for x, y in poly] if len(poly) >= 3 else []


def _reproject_pitch_lines(H_960: np.ndarray | None) -> list[list[list[float]]]:
    """Project standard 105x68m pitch polylines back to 1280x720 image coords for H check."""
    if H_960 is None or not np.isfinite(H_960).all() or abs(float(np.linalg.det(H_960))) < 1e-12:
        return []
    try:
        H_inv = np.linalg.inv(H_960)
    except np.linalg.LinAlgError:
        return []
    # Align sign so pitch center (52.5, 34) has positive w
    c_w = H_inv[2, 0] * 52.5 + H_inv[2, 1] * 34.0 + H_inv[2, 2]
    if c_w < 0:
        H_inv = -H_inv
    segs: list[list[list[float]]] = []
    for line in PITCH_MARKINGS_M:
        hom = np.c_[line, np.ones(len(line), dtype=np.float64)]
        q = hom @ H_inv.T
        cur: list[list[float]] = []
        for row in q:
            if row[2] <= 1e-3:
                if len(cur) >= 2:
                    segs.append(cur)
                cur = []
                continue
            x = (row[0] / row[2]) / CALIB_SCALE
            y = (row[1] / row[2]) / CALIB_SCALE
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            x = float(np.clip(x, -400.0, WIDTH + 400.0))
            y = float(np.clip(y, -400.0, HEIGHT + 400.0))
            cur.append([round(x, 1), round(y, 1)])
        if len(cur) >= 2:
            segs.append(cur)
    # Keep only segments with at least one point reasonably close to screen
    kept = [s for s in segs if any(-80 <= px <= WIDTH + 80 and -80 <= py <= HEIGHT + 80 for px, py in s)]
    return kept


def _torso_median_bgr(img: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    x1, y1, x2, y2 = map(int, box)
    h, w = y2 - y1, x2 - x1
    if h < 24 or w < 10:
        return None
    tx1 = max(0, x1 + int(0.2 * w))
    tx2 = min(img.shape[1], x2 - int(0.2 * w))
    ty1 = max(0, y1 + int(0.15 * h))
    ty2 = min(img.shape[0], y1 + int(0.55 * h))
    crop = img[ty1:ty2, tx1:tx2]
    if not crop.size:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    grass = (hsv[:, 0] >= 28) & (hsv[:, 0] <= 90) & (hsv[:, 1] >= 40)
    bgr = crop.reshape(-1, 3)[~grass]
    if len(bgr) < 8:
        return None
    return np.median(bgr, axis=0)


def _bgr_to_hex(bgr: np.ndarray) -> str:
    b, g, r = [int(np.clip(round(float(v)), 0, 255)) for v in bgr]
    return f"#{r:02x}{g:02x}{b:02x}"


def _fast_kmeans2(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic farthest-pair 2-means (~0.3 ms vs 200 ms sklearn KMeans)."""
    c0 = pts[int(np.argmax(np.sum((pts - pts.mean(0)) ** 2, axis=1)))]
    c1 = pts[int(np.argmax(np.sum((pts - c0) ** 2, axis=1)))]
    centers = np.vstack([c0, c1]).astype(np.float64)
    for _ in range(12):
        d0 = np.sum((pts - centers[0]) ** 2, axis=1)
        d1 = np.sum((pts - centers[1]) ** 2, axis=1)
        m1 = d1 < d0
        if not np.any(m1) or np.all(m1):
            break
        nc0 = pts[~m1].mean(0)
        nc1 = pts[m1].mean(0)
        if np.allclose(nc0, centers[0], atol=1e-3) and np.allclose(nc1, centers[1], atol=1e-3):
            centers[0], centers[1] = nc0, nc1
            break
        centers[0], centers[1] = nc0, nc1
    d0 = np.sum((pts - centers[0]) ** 2, axis=1)
    d1 = np.sum((pts - centers[1]) ** 2, axis=1)
    return centers, (d1 < d0).astype(np.int32)


def _extract_live_jersey(
    img: np.ndarray,
    box: np.ndarray,
    others: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool] | None:
    """Fast shadow-resistant 6D Lab jersey feature & swatch BGR (< 0.5 ms/frame avg)."""
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    h, w = y2 - y1, x2 - x1
    if h < 20 or w < 8:
        return None
    tx1 = max(0, x1 + (w * 22) // 100)
    tx2 = min(img.shape[1], x2 - (w * 22) // 100)
    ty1 = max(0, y1 + (h * 18) // 100)
    ty2 = min(img.shape[0], y1 + (h * 48) // 100)
    if tx2 <= tx1 or ty2 <= ty1:
        return None
    crop = img[ty1:ty2, tx1:tx2]
    if not crop.size:
        return None
    if crop.shape[0] > 16 or crop.shape[1] > 16:
        crop = cv2.resize(crop, (min(16, crop.shape[1]), min(16, crop.shape[0])), interpolation=cv2.INTER_AREA)

    overlapped = False
    if others is not None and len(others):
        area = float(max((tx2 - tx1) * (ty2 - ty1), 1))
        lo_x = np.maximum(tx1, others[:, 0])
        lo_y = np.maximum(ty1, others[:, 1])
        hi_x = np.minimum(tx2, others[:, 2])
        hi_y = np.minimum(ty2, others[:, 3])
        inter = np.maximum(0.0, hi_x - lo_x) * np.maximum(0.0, hi_y - lo_y)
        overlapped = bool((inter / area).max() > 0.20)

    bgr = crop.reshape(-1, 3)
    b_ch = bgr[:, 0].astype(np.int16)
    g_ch = bgr[:, 1].astype(np.int16)
    r_ch = bgr[:, 2].astype(np.int16)
    grass = (g_ch > r_ch + 12) & (g_ch > b_ch + 12) & (g_ch >= 45)
    keep_mask = ~grass
    n_keep = int(keep_mask.sum())
    if n_keep >= 6:
        keep_bgr = bgr[keep_mask]
    elif len(bgr) >= 6:
        keep_bgr = bgr
        n_keep = len(bgr)
    else:
        return None

    keep_lab = cv2.cvtColor(keep_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
    L = keep_lab[:, 0]
    a = keep_lab[:, 1] - 128.0
    b = keep_lab[:, 2] - 128.0
    chroma2 = a * a + b * b
    k_top = max(3, (n_keep * 45) // 100)
    top_idx = np.argpartition(chroma2, n_keep - k_top)[n_keep - k_top:]

    med_L = float(np.median(L))
    med_a = float(np.median(a))
    med_b = float(np.median(b))
    p75_L = float(np.partition(L, (n_keep * 3) // 4)[(n_keep * 3) // 4])
    dom_a = float(np.median(a[top_idx]))
    dom_b = float(np.median(b[top_idx]))

    feat = np.array([
        0.55 * med_L,
        1.35 * med_a,
        1.35 * med_b,
        0.35 * p75_L,
        0.85 * dom_a,
        0.85 * dom_b,
    ], dtype=np.float64)

    if float(np.median(chroma2[top_idx])) >= 324.0:
        swatch_bgr = np.median(keep_bgr[top_idx], axis=0).astype(np.float64)
    else:
        swatch_bgr = np.median(keep_bgr, axis=0).astype(np.float64)
    return feat, swatch_bgr, overlapped


class LiveTeamClassifier:
    """Shadow-resistant online Lab team classifier with progressive refit & manual lock."""

    def __init__(self) -> None:
        self.samples: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=240)
        self.sample_frames: set[int] = set()
        self.frame_sample_counts: dict[int, int] = {}
        self.centers: np.ndarray | None = None
        self.max_dist: float = 58.0
        self.kit_hex: list[str] | None = None
        self.manual_locked: bool = False
        self.votes: dict[int, list[float]] = {}
        self.last_team: dict[int, int] = {}
        self._next_refit_at: int = 24
        self._refit_steps = (24, 60, 120, 200)

    @property
    def ready(self) -> bool:
        return self.centers is not None

    def reset(self) -> None:
        self.samples.clear()
        self.sample_frames.clear()
        self.frame_sample_counts.clear()
        self.centers = None
        self.max_dist = 58.0
        self.kit_hex = None
        self.manual_locked = False
        self.votes.clear()
        self.last_team.clear()
        self._next_refit_at = self._refit_steps[0]

    def add_sample(
        self,
        frame_idx: int,
        feat: np.ndarray,
        bgr: np.ndarray,
        conf: float,
        overlapped: bool,
    ) -> None:
        if self.manual_locked or overlapped or conf < 0.42:
            return
        cnt = self.frame_sample_counts.get(frame_idx, 0)
        if cnt >= 6:
            return
        self.frame_sample_counts[frame_idx] = cnt + 1
        if len(self.frame_sample_counts) > 300:
            oldest = next(iter(self.frame_sample_counts))
            self.frame_sample_counts.pop(oldest, None)
        self.samples.append((feat, bgr))
        self.sample_frames.add(frame_idx)

        n = len(self.samples)
        if n >= self._next_refit_at and len(self.sample_frames) >= 4:
            self._fit_auto()
            next_val = 999999
            for step in self._refit_steps:
                if step > n:
                    next_val = step
                    break
            self._next_refit_at = next_val

    def _fit_auto(self) -> None:
        if len(self.samples) < 16:
            return
        feats = np.stack([s[0] for s in self.samples], axis=0)
        bgrs = np.stack([s[1] for s in self.samples], axis=0)

        # Outlier trimming to remove referees and goalkeepers
        med = np.median(feats, axis=0)
        d_med = np.linalg.norm(feats - med, axis=1)
        keep_mask = d_med <= np.percentile(d_med, 90)
        kept_f = feats[keep_mask]
        kept_b = bgrs[keep_mask]
        if len(kept_f) < 12:
            return

        new_centers, labels = _fast_kmeans2(kept_f)
        c0_cnt = int((labels == 0).sum())
        c1_cnt = int((labels == 1).sum())
        if min(c0_cnt, c1_cnt) < 0.18 * len(kept_f):
            return

        sep = float(np.linalg.norm(new_centers[0] - new_centers[1]))
        if sep < 16.0:
            return

        swapped = False
        if self.centers is not None:
            keep_cost = float(np.linalg.norm(new_centers[0] - self.centers[0]) + np.linalg.norm(new_centers[1] - self.centers[1]))
            swap_cost = float(np.linalg.norm(new_centers[0] - self.centers[1]) + np.linalg.norm(new_centers[1] - self.centers[0]))
            if swap_cost < keep_cost:
                new_centers = new_centers[[1, 0]]
                swapped = True
        else:
            if new_centers[1, 0] > new_centers[0, 0]:
                new_centers = new_centers[[1, 0]]
                swapped = True

        d0 = np.linalg.norm(kept_f - new_centers[0], axis=1)
        d1 = np.linalg.norm(kept_f - new_centers[1], axis=1)
        min_d = np.minimum(d0, d1)
        self.centers = new_centers
        self.max_dist = max(42.0, float(np.percentile(min_d, 95) * 1.35))

        lab_a = 1 if swapped else 0
        lab_b = 0 if swapped else 1
        swatches = ["#38bdf8", "#ff4d5a"]
        for out_idx, lbl in ((0, lab_a), (1, lab_b)):
            sub = kept_b[labels == lbl]
            if len(sub):
                swatches[out_idx] = _bgr_to_hex(np.median(sub, axis=0))
        self.kit_hex = swatches

    def set_manual_centers(
        self,
        feat_a: np.ndarray,
        bgr_a: np.ndarray,
        feat_b: np.ndarray,
        bgr_b: np.ndarray,
    ) -> None:
        self.centers = np.vstack([feat_a, feat_b]).astype(np.float64)
        self.manual_locked = True
        sep = float(np.linalg.norm(feat_a - feat_b))
        self.max_dist = max(45.0, sep * 1.15)
        self.kit_hex = [_bgr_to_hex(bgr_a), _bgr_to_hex(bgr_b)]
        self.votes.clear()
        self.last_team.clear()

    def predict_instant(self, feat: np.ndarray | None) -> int:
        if self.centers is None or feat is None:
            return -1
        d = np.linalg.norm(self.centers - feat, axis=1)
        d0, d1 = float(d[0]), float(d[1])
        if min(d0, d1) > self.max_dist:
            return -1
        margin = abs(d1 - d0) / (d0 + d1 + 1e-6)
        if margin < 0.08:
            return -1
        return 0 if d0 <= d1 else 1

    def predict_track(
        self,
        tid: int,
        feat: np.ndarray | None,
        conf: float,
        overlapped: bool,
    ) -> int:
        if self.centers is None:
            return -1
        if feat is not None and conf >= 0.30:
            d = np.linalg.norm(self.centers - feat, axis=1)
            d0, d1 = float(d[0]), float(d[1])
            margin = abs(d1 - d0) / (d0 + d1 + 1e-6)
            if min(d0, d1) <= self.max_dist and margin >= 0.07:
                winner = 0 if d0 <= d1 else 1
                w = float(margin * conf * (0.35 if overlapped else 1.0))
                v = self.votes.get(tid)
                if v is None:
                    v = [0.0, 0.0]
                    self.votes[tid] = v
                else:
                    v[0] *= 0.78
                    v[1] *= 0.78
                v[winner] += w
                tot = v[0] + v[1]
                if tot > 8.0:
                    sc = 8.0 / tot
                    v[0] *= sc
                    v[1] *= sc

        v = self.votes.get(tid)
        if v is None:
            return self.last_team.get(tid, -1)
        v0, v1 = v[0], v[1]
        tot = v0 + v1
        if tot <= 1e-6:
            return self.last_team.get(tid, -1)

        best = 0 if v0 >= v1 else 1
        ratio = max(v0, v1) / tot
        prev = self.last_team.get(tid)
        if prev in (0, 1):
            if best != prev and ratio >= 0.60 and tot >= 0.22:
                chosen = best
            else:
                chosen = prev
        else:
            if ratio >= 0.58:
                chosen = best
            else:
                return -1

        self.last_team[tid] = chosen
        return chosen


class TensorRTOsnet:
    """Dynamic-batch (1..32) Sports OSNet x1.0 FP16 ReID encoder via TensorRT 10."""

    def __init__(self, engine_path: Path) -> None:
        import tensorrt as trt

        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize ReID engine: {engine_path}")
        self._ctx = self._engine.create_execution_context()
        self._in_name = self._engine.get_tensor_name(0)
        self._out_name = self._engine.get_tensor_name(1)
        self._stream = torch.cuda.Stream()
        self._mean = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
        self._out_buf = torch.empty((32, 512), device="cuda", dtype=torch.float32)

    @torch.inference_mode()
    def encode_boxes(self, frame_bgr: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
        n_total = len(boxes_xyxy)
        if n_total == 0:
            return np.empty((0, 512), dtype=np.float32)
        with torch.cuda.stream(self._stream):
            t_fr = torch.from_numpy(frame_bgr).cuda(non_blocking=True)
            t_rgb = t_fr[:, :, [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0
            b_t = torch.from_numpy(np.ascontiguousarray(boxes_xyxy, dtype=np.float32)).cuda(non_blocking=True)
            rois = torch.cat([torch.zeros((n_total, 1), device="cuda", dtype=torch.float32), b_t], dim=1)
            all_crops = ((roi_align(t_rgb, rois, output_size=(256, 128), aligned=True) - self._mean) / self._std).contiguous()

            chunks: list[np.ndarray] = []
            for start in range(0, n_total, 32):
                batch = all_crops[start:start + 32].contiguous()
                n = int(batch.shape[0])
                self._ctx.set_input_shape(self._in_name, (n, 3, 256, 128))
                self._ctx.set_tensor_address(self._in_name, int(batch.data_ptr()))
                self._ctx.set_tensor_address(self._out_name, int(self._out_buf[:n].data_ptr()))
                self._ctx.execute_async_v3(int(self._stream.cuda_stream))
                vec = F.normalize(self._out_buf[:n], dim=1)
                chunks.append(vec.cpu().numpy())
        self._stream.synchronize()
        return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


def _filter_people_detections(
    frame: np.ndarray,
    boxes_np: np.ndarray,
    conf_min: float = 0.28,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter YOLO outputs; require high confidence + grass foot context for referees."""
    if not len(boxes_np):
        empty = np.empty((0, 6), dtype=np.float32)
        return empty, empty
    cls_col = boxes_np[:, 5].astype(int)
    balls = boxes_np[cls_col == 3]
    raw_people = boxes_np[cls_col != 3]
    if not len(raw_people):
        return np.empty((0, 6), dtype=np.float32), balls

    H, W = frame.shape[:2]
    kept: list[np.ndarray] = []
    for row in raw_people:
        c = int(row[5])
        conf = float(row[4])
        if c == 2:
            if conf < 0.55:
                continue
            x1 = max(0, int(row[0]))
            x2 = min(W, int(row[2]))
            y2 = int(row[3])
            py1 = max(0, y2 - 4)
            py2 = min(H, y2 + 12)
            if x2 <= x1 or py2 <= py1:
                continue
            patch = frame[py1:py2, x1:x2]
            b = patch[:, :, 0].astype(np.int16)
            g = patch[:, :, 1].astype(np.int16)
            r = patch[:, :, 2].astype(np.int16)
            grass_frac = float(((g > r + 10) & (g > b + 10) & (g >= 40)).mean())
            if grass_frac < 0.15:
                continue
        else:
            if conf < conf_min:
                continue
        kept.append(row)
    people = np.stack(kept, axis=0) if kept else np.empty((0, 6), dtype=np.float32)
    return people, balls


def _make_botsort(with_reid: bool = False) -> BOTSORT:
    cfg = yaml.safe_load((ROOT / "configs/botsort_local.yaml").read_text())
    cfg.update(
        with_reid=with_reid,
        appearance_thresh=0.55 if with_reid else 0.8,
        proximity_thresh=0.5,
        occ_iou_thresh=0.5,
        occ_sim_thresh=0.7,
        occ_buffer_frames=24,
    )
    tr = BOTSORT(SimpleNamespace(**cfg))
    if with_reid:
        tr.encoder = lambda vec, xywh: vec.copy()
    return tr


class ModelHub:
    """Thread-safe lazy singleton for GPU models."""

    def __init__(self) -> None:
        self.gpu_lock = threading.Lock()
        self._v7: YOLO | None = None
        self._v8: YOLO | None = None
        self._v7_is_trt = False
        self._v8_is_trt = False
        self._v8_is_fallback = False
        self._reid: TensorRTOsnet | None = None
        self._reid_tried = False
        self._nbjw: tuple | None = None
        self.device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    def get_reid(self) -> TensorRTOsnet | None:
        if not self._reid_tried:
            self._reid_tried = True
            if torch.cuda.is_available() and OSNET_ENGINE.exists():
                try:
                    self._reid = TensorRTOsnet(OSNET_ENGINE)
                except Exception:
                    self._reid = None
        return self._reid

    def get_v7(self) -> YOLO:
        if self._v7 is None:
            if torch.cuda.is_available() and V7_ENGINE.exists():
                try:
                    self._v7 = YOLO(str(V7_ENGINE), task="detect")
                    self._v7_is_trt = True
                except Exception:
                    self._v7 = YOLO(str(V7_WEIGHTS))
                    self._v7_is_trt = False
            else:
                self._v7 = YOLO(str(V7_WEIGHTS))
                self._v7_is_trt = False
        return self._v7

    def get_v8(self) -> tuple[YOLO, bool]:
        if self._v8 is None:
            if torch.cuda.is_available() and V8_ENGINE.exists():
                try:
                    self._v8 = YOLO(str(V8_ENGINE), task="detect")
                    self._v8_is_trt = True
                    self._v8_is_fallback = False
                    return self._v8, self._v8_is_fallback
                except Exception:
                    self._v8_is_trt = False
            if V8_WEIGHTS.exists():
                self._v8 = YOLO(str(V8_WEIGHTS))
                self._v8_is_trt = False
                self._v8_is_fallback = False
            else:
                self._v8 = self.get_v7()
                self._v8_is_trt = self._v7_is_trt
                self._v8_is_fallback = True
        return self._v8, self._v8_is_fallback

    def get_nbjw(self):
        if self._nbjw is None:
            cfg_path = ROOT / "references/upstream/sn-gamestate/sn_gamestate/configs/modules/pitch/nbjw_calib.yaml"
            cfg = yaml.safe_load(cfg_path.read_text())
            m_kp = get_cls_net(cfg["cfg"])
            m_kp.load_state_dict(torch.load(ROOT / "weights/SV_kp", map_location="cpu", weights_only=True))
            m_kp.eval().cuda().half()
            m_ln = get_lines(cfg["cfg_l"])
            m_ln.load_state_dict(torch.load(ROOT / "weights/SV_lines", map_location="cpu", weights_only=True))
            m_ln.eval().cuda().half()
            self._nbjw = (m_kp, m_ln)
        return self._nbjw

    def warmup_fast(self) -> None:
        """Pre-warm V7 FP16 kernels on startup so first YouTube click has zero compile stall."""
        if not torch.cuda.is_available():
            return
        try:
            dummy = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
            with self.gpu_lock:
                yolo = self.get_v7()
                imgsz = (544, 960) if self._v7_is_trt else 960
                for _ in range(2):
                    yolo.predict(dummy, device=0, quantize=16, imgsz=imgsz, conf=0.12, verbose=False)
                reid = self.get_reid()
                if reid is not None:
                    d_boxes = np.array([[50, 100, 100, 220], [150, 100, 200, 220], [250, 100, 300, 220], [350, 100, 400, 220]], dtype=np.float32)
                    reid.encode_boxes(dummy, d_boxes)
                torch.cuda.synchronize()
        except Exception:
            pass

    @torch.inference_mode()
    def solve_nbjw_sync(self, small_rgb_960: np.ndarray) -> np.ndarray | None:
        """Run NBJW forward pass under gpu_lock, RANSAC outside lock."""
        with self.gpu_lock:
            m_kp, m_ln = self.get_nbjw()
            x = torch.from_numpy(small_rgb_960).permute(2, 0, 1).unsqueeze(0).cuda().half() / 255.0
            h_kp = m_kp(x)[:, :-1].float()
            kp_d = coords_to_dict(peaks(h_kp), 0.1449)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        fit_res = _fit_kp(kp_d[0])
        if fit_res is None:
            with self.gpu_lock:
                m_kp, m_ln = self.get_nbjw()
                x = torch.from_numpy(small_rgb_960).permute(2, 0, 1).unsqueeze(0).cuda().half() / 255.0
                h_ln = m_ln(x)[:, :-1].float()
                ln_d = coords_to_dict(ends(h_ln), 0.2983)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            ext = complete_keypoints(kp_d, ln_d, 960, 540)
            fit_res = _fit_kp(ext[0])
        if fit_res is None:
            return None
        return cv2.findHomography(GRID, fit_res[0], 0)[0]


HUB = ModelHub()


class FastCameraMotion:
    """0.5 ms translation-only camera motion estimator using 160x90 phaseCorrelate."""

    def __init__(self, pw: int = 160, ph: int = 90) -> None:
        self.pw = pw
        self.ph = ph
        self.scale_x = WIDTH / float(pw)
        self.scale_y = HEIGHT / float(ph)
        self.hann = cv2.createHanningWindow((pw, ph), cv2.CV_32F)
        self.prev: np.ndarray | None = None

    def reset(self) -> None:
        self.prev = None

    def apply(self, frame: np.ndarray, detections=None) -> np.ndarray:
        small = cv2.resize(frame, (self.pw, self.ph), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self.prev is None:
            self.prev = gray
            return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        (dx, dy), resp = cv2.phaseCorrelate(self.prev, gray, self.hann)
        self.prev = gray
        if resp < 0.08 or not (math.isfinite(dx) and math.isfinite(dy)):
            return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        tx = dx * self.scale_x
        ty = dy * self.scale_y
        if math.hypot(tx, ty) > 90.0:
            return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty]], dtype=np.float64)


class LiveTrackingSession:
    """Smooth ~25 FPS causal tracking session with async NBJW & Freeze-Frame Inspector."""

    def __init__(self, mode: str = "fast") -> None:
        self.mode = "tactical" if mode == "tactical" else "fast"
        self.tracker = _make_botsort(with_reid=(HUB.get_reid() is not None))
        self.gmc = FastCameraMotion()
        self.prev_hist: np.ndarray | None = None
        self.scene_cuts = 0
        self.processed = 0
        self._force_det = True

        # Live shadow-resistant Lab team classifier
        self.team_clf = LiveTeamClassifier()
        self.defend_side = {"0": 0, "1": 1}

        # Stride-2 motion prediction state
        self._prev_tracks: list[dict] = []
        self._last_vel_by_tid: dict[int, np.ndarray] = {}
        self._last_center_by_tid: dict[int, np.ndarray] = {}
        self._last_ball_conf = 0.0

        # Ball trail & causal spotlight
        self.ball_trail: list[list[float]] = []  # [x, y, interp]
        self.ball_vel = np.zeros(2, dtype=np.float64)
        self.ball_gap = 0
        self.holder_votes: deque[tuple[int, int] | None] = deque(maxlen=5)
        self.player_trails: dict[int, list[list[float]]] = {}

        # Rolling 60-frame buffer for Freeze-Frame Inspector & -1/+1 stepping
        self.history: deque[tuple[int, float, np.ndarray, list[list], list[float] | None]] = deque(maxlen=60)
        self.inspect_pos = -1

        # Async background NBJW calibration worker
        self.cum_G = np.eye(3, dtype=np.float64)
        self._calib_lock = threading.Lock()
        self._calib_cond = threading.Condition(self._calib_lock)
        self._calib_req: tuple[int, np.ndarray, np.ndarray, int] | None = None
        self._calib_busy = False
        self._calib_stop = False
        self._calib_gen = 0
        self._calib_ref: tuple[int, np.ndarray, int] | None = None  # (req_idx, H_at_req @ G_at_req, gen)
        self._last_submit_idx = -999
        self._calib_thread = threading.Thread(target=self._calib_worker, daemon=True)
        self._calib_thread.start()

        self.last_H: np.ndarray | None = None
        self.last_fov: list[list[float]] = []
        self.last_pitch_lines: list[list[list[float]]] = []
        self.heat_raw = [np.zeros((HEAT_H, HEAT_W), dtype=np.float32), np.zeros((HEAT_H, HEAT_W), dtype=np.float32)]
        self.heat_u8: dict[str, list[int]] = {"0": [0] * (HEAT_W * HEAT_H), "1": [0] * (HEAT_W * HEAT_H)}
        self._heat_counter = 0

        # Rolling FPS meter
        self._frame_times: deque[float] = deque(maxlen=25)
        self._last_proc_t: float | None = None

    def close(self) -> None:
        with self._calib_cond:
            self._calib_stop = True
            self._calib_cond.notify_all()
        try:
            self._calib_thread.join(timeout=1.5)
        except Exception:
            pass

    def _calib_worker(self) -> None:
        while True:
            with self._calib_cond:
                while self._calib_req is None and not self._calib_stop:
                    self._calib_cond.wait(timeout=0.2)
                if self._calib_stop:
                    return
                req_idx, rgb_960, G_snap, req_gen = self._calib_req
                self._calib_req = None
                self._calib_busy = True
            try:
                H_req = HUB.solve_nbjw_sync(rgb_960)
                if H_req is not None:
                    with self._calib_lock:
                        if req_gen == self._calib_gen:
                            self._calib_ref = (req_idx, H_req @ G_snap, req_gen)
            except Exception:
                pass
            finally:
                with self._calib_cond:
                    self._calib_busy = False

    def _submit_calib(self, frame_idx: int, frame_bgr: np.ndarray) -> None:
        with self._calib_lock:
            if self._calib_busy or (frame_idx - self._last_submit_idx) < 12:
                return
            self._last_submit_idx = frame_idx
            small = cv2.resize(frame_bgr, (960, 540), interpolation=cv2.INTER_LINEAR)
            rgb = small[:, :, ::-1].copy()
            self._calib_req = (frame_idx, rgb, self.cum_G.copy(), self._calib_gen)
            self._calib_cond.notify_all()

    def set_mode(self, mode: str) -> None:
        new_mode = "tactical" if mode == "tactical" else "fast"
        if new_mode == self.mode:
            return
        self.mode = new_mode
        self._force_det = True
        if new_mode == "fast":
            with self._calib_lock:
                self._calib_gen += 1
                self._calib_ref = None
                self._calib_req = None
            self.last_H = None
            self.last_fov = []
            self.last_pitch_lines = []
        else:
            with self._calib_lock:
                self._last_submit_idx = -999

    def relearn_teams(self) -> None:
        self.team_clf.reset()

    def reset_heatmap(self) -> None:
        self.heat_raw = [np.zeros((HEAT_H, HEAT_W), dtype=np.float32), np.zeros((HEAT_H, HEAT_W), dtype=np.float32)]
        self.heat_u8 = {"0": [0] * (HEAT_W * HEAT_H), "1": [0] * (HEAT_W * HEAT_H)}
        self._heat_counter = 0

    def _reset_scene(self) -> None:
        self.tracker = _make_botsort(with_reid=(HUB.get_reid() is not None))
        self.gmc.reset()
        self.ball_trail.clear()
        self.ball_vel[:] = 0.0
        self.ball_gap = 0
        self._last_ball_conf = 0.0
        self.holder_votes.clear()
        self.player_trails.clear()
        self._prev_tracks.clear()
        self._last_vel_by_tid.clear()
        self._last_center_by_tid.clear()
        self.cum_G = np.eye(3, dtype=np.float64)
        with self._calib_lock:
            self._calib_gen += 1
            self._calib_ref = None
            self._calib_req = None
            self._last_submit_idx = -999
        self.last_H = None
        self.last_fov = []
        self.last_pitch_lines = []
        self._force_det = True

    def _check_scene(self, frame: np.ndarray) -> tuple[bool, float, bool]:
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        grass_mask = (hsv[:, :, 0] >= 26) & (hsv[:, :, 0] <= 92) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 30)
        grass_ratio = float(grass_mask.mean())
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        cut = False
        if self.prev_hist is not None:
            corr = float(cv2.compareHist(self.prev_hist, hist, cv2.HISTCMP_CORREL))
            if corr < 0.50:
                cut = True
                self.scene_cuts += 1
                self._reset_scene()
        self.prev_hist = hist
        return grass_ratio >= 0.17, grass_ratio, cut

    def _update_heatmaps(self) -> None:
        smoothed = []
        top = 1e-6
        for tm in (0, 1):
            g = self.heat_raw[tm].copy()
            for _ in range(2):
                g = np.apply_along_axis(lambda r: np.convolve(r, HEAT_KERNEL, mode="same"), 1, g)
                g = np.apply_along_axis(lambda c: np.convolve(c, HEAT_KERNEL, mode="same"), 0, g)
            top = max(top, float(g.max()))
            smoothed.append(g)
        for tm in (0, 1):
            norm = np.sqrt(smoothed[tm] / top) * 255.0
            self.heat_u8[str(tm)] = [int(round(float(v))) for v in norm.ravel()]

    def _run_yolo(self, frame: np.ndarray) -> tuple[np.ndarray, float, str]:
        with HUB.gpu_lock:
            if self.mode == "tactical":
                yolo, used_fb = HUB.get_v8()
                if used_fb:
                    imgsz = (544, 960) if HUB._v7_is_trt else 960
                    det_name = "V7 · TRT FP16" if HUB._v7_is_trt else "V7 (fallback)"
                elif HUB._v8_is_trt:
                    imgsz = (736, 1280)
                    det_name = "V8 · TRT FP16"
                else:
                    imgsz = 1280
                    det_name = "V8 · YOLO26m"
            else:
                yolo = HUB.get_v7()
                if HUB._v7_is_trt:
                    imgsz = (544, 960)
                    det_name = "V7 · TRT FP16"
                else:
                    imgsz = 960
                    det_name = "V7 · YOLO11s"
            t0 = time.perf_counter()
            res = yolo.predict(
                frame,
                device=0,
                quantize=16,
                imgsz=imgsz,
                conf=0.12,
                iou=0.55,
                verbose=False,
            )[0]
            boxes_np = res.boxes.data.cpu().numpy()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            yolo_ms = (time.perf_counter() - t0) * 1000.0
        return boxes_np, yolo_ms, det_name

    def _project_players_and_heat(self, players_out: list[list], H: np.ndarray, accumulate_heat: bool) -> None:
        if not players_out:
            return
        uv_pts = np.float64([[((p[3] + p[5]) * 0.5) * CALIB_SCALE, p[6] * CALIB_SCALE] for p in players_out])
        m_pts = _project(H, uv_pts)
        t0_xs, t1_xs = [], []
        for p, (xm, ym) in zip(players_out, m_pts):
            if math.isfinite(float(xm)) and math.isfinite(float(ym)) and -2.0 <= xm <= PITCH_W + 2.0 and -2.0 <= ym <= PITCH_H + 2.0:
                p[7] = round(float(xm), 1)
                p[8] = round(float(ym), 1)
                if p[2] == 0:
                    if p[1] == 0:
                        t0_xs.append(float(xm))
                    elif p[1] == 1:
                        t1_xs.append(float(xm))
        if t0_xs and t1_xs:
            m0, m1 = float(np.median(t0_xs)), float(np.median(t1_xs))
            self.defend_side = {"0": 0, "1": 1} if m0 <= m1 else {"0": 1, "1": 0}
            for p in players_out:
                if p[2] == 1 and p[7] is not None:
                    p[1] = 0 if abs(p[7] - m0) <= abs(p[7] - m1) else 1
        if accumulate_heat:
            for tm in (0, 1):
                pts_tm = [
                    (p[7], p[8])
                    for p in players_out
                    if p[2] == 0 and p[1] == tm and p[7] is not None and 0 <= p[7] <= PITCH_W and 0 <= p[8] <= PITCH_H
                ]
                if 1 <= len(pts_tm) <= 10:
                    for xm, ym in pts_tm:
                        ix = min(HEAT_W - 1, max(0, int((xm / PITCH_W) * HEAT_W)))
                        iy = min(HEAT_H - 1, max(0, int((ym / PITCH_H) * HEAT_H)))
                        self.heat_raw[tm][iy, ix] += 1.0
            self._heat_counter += 1
            if self._heat_counter % 4 == 1:
                self._update_heatmaps()

    @torch.inference_mode()
    def process_frame(self, frame_idx: int, media_time: float, frame: np.ndarray) -> tuple[bytes, dict]:
        t_all = time.perf_counter()
        self.processed += 1
        is_tactical_view, grass_ratio, scene_cut = self._check_scene(frame)
        run_det = True
        self._force_det = False

        # 1. Every-frame real YOLO (Stride-1: V7@960 ~22.5ms, V8@1280 ~25.6ms — zero interpolation snap!)
        yolo_ms = 0.0
        det_name = "V8 · YOLO26m" if self.mode == "tactical" else "V7 · YOLO11s"
        if run_det:
            boxes_np, yolo_ms, det_name = self._run_yolo(frame)
            people, balls = _filter_people_detections(frame, boxes_np, conf_min=0.28)
        else:
            people = np.empty((0, 6), dtype=np.float32)
            balls = np.empty((0, 6), dtype=np.float32)

        # 2. Fast GMC(downscale=4) + OSNet TRT ReID + BoT-SORT
        t0 = time.perf_counter()
        warp = self.gmc.apply(frame, people[:, :5] if (run_det and len(people)) else None)
        if warp is None or not np.isfinite(warp).all():
            warp = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

        players_out: list[list] = []
        active_ids: set[int] = set()

        if run_det:
            self.tracker.gmc.apply = lambda *args, _w=warp: _w
            if len(people):
                bx_in = people[:, :6].copy()
                bx_in[:, 5] = 0
                reid = HUB.get_reid()
                if reid is not None:
                    with HUB.gpu_lock:
                        reid_vecs = reid.encode_boxes(frame, people[:, :4])
                    det_name = f"{det_name} + ReID"
                    hits = self.tracker.update(Boxes(bx_in, (HEIGHT, WIDTH)).numpy(), np.empty(1), feats=reid_vecs)
                else:
                    hits = self.tracker.update(Boxes(bx_in, (HEIGHT, WIDTH)).numpy(), np.empty(1))
            else:
                hits = []

            new_prev_tracks: list[dict] = []
            for h in hits:
                x1, y1, x2, y2 = float(h[0]), float(h[1]), float(h[2]), float(h[3])
                tid = int(h[4])
                j = int(h[-1])
                if not (0 <= j < len(people)):
                    continue
                orig_cls = int(people[j, 5])
                conf = float(people[j, 4])
                active_ids.add(tid)

                cx, cy = (x1 + x2) * 0.5, y2
                old_c = self._last_center_by_tid.get(tid)
                old_v = self._last_vel_by_tid.get(tid, np.zeros(2, dtype=np.float64))
                if old_c is not None:
                    wc = warp[:, :2] @ old_c + warp[:, 2]
                    vel = 0.5 * old_v + 0.5 * (np.array([cx, cy]) - wc)
                else:
                    vel = np.zeros(2, dtype=np.float64)
                vel = np.clip(vel, -28.0, 28.0)
                self._last_center_by_tid[tid] = np.array([cx, cy], dtype=np.float64)
                self._last_vel_by_tid[tid] = vel

                prev_pts = self.player_trails.get(tid, [])
                if prev_pts:
                    arr = np.asarray(prev_pts, dtype=np.float64)
                    warped = arr @ warp[:, :2].T + warp[:, 2]
                    if np.linalg.norm(warped[-1] - np.array([cx, cy])) > 85.0:
                        prev_pts = []
                    else:
                        prev_pts = [[float(wx), float(wy)] for wx, wy in warped]
                prev_pts.append([cx, cy])
                self.player_trails[tid] = prev_pts[-18:]

                # Shadow-resistant Lab jersey sampling & EMA track voting
                team = -1
                if orig_cls == 0 and is_tactical_view:
                    need_sample = (len(self.team_clf.samples) < 240) and (not self.team_clf.manual_locked) and (self.processed % 2 == 1)
                    need_jersey = (
                        (not self.team_clf.ready)
                        or need_sample
                        or (tid not in self.team_clf.last_team)
                        or (self.processed % 5 == 1)
                    )
                    if need_jersey:
                        others = np.delete(people[:, :4], j, axis=0) if len(people) > 1 else np.empty((0, 4))
                        ext = _extract_live_jersey(frame, people[j, :4], others)
                        if ext is not None:
                            jf, swatch_bgr, ov_flag = ext
                            if need_sample:
                                self.team_clf.add_sample(frame_idx, jf, swatch_bgr, conf, ov_flag)
                            if self.team_clf.ready:
                                team = self.team_clf.predict_track(tid, jf, conf, ov_flag)
                        elif self.team_clf.ready:
                            team = int(self.team_clf.last_team.get(tid, -1))
                    elif self.team_clf.ready:
                        team = int(self.team_clf.last_team.get(tid, -1))

                new_prev_tracks.append({
                    "tid": tid, "team": team, "cls": orig_cls, "conf": conf,
                    "box": np.array([x1, y1, x2, y2], dtype=np.float64), "vel": vel,
                })
                players_out.append([tid, team, orig_cls, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), None, None, round(conf, 2)])

            self._prev_tracks = new_prev_tracks
            if len(self.player_trails) > 80:
                self.player_trails = {k: v for k, v in self.player_trails.items() if k in active_ids}
        else:
            # Odd frame: warp previous tracks via GMC + 0.5 * damped velocity (< 1 ms)
            next_prev: list[dict] = []
            for tk in self._prev_tracks:
                bx = tk["box"]
                w, h = bx[2] - bx[0], bx[3] - bx[1]
                cx, cy = (bx[0] + bx[2]) * 0.5, bx[3]
                w_pt = warp[:, :2] @ np.array([cx, cy]) + warp[:, 2]
                nx = float(np.clip(w_pt[0] + 0.5 * tk["vel"][0], 0.0, WIDTH))
                ny = float(np.clip(w_pt[1] + 0.5 * tk["vel"][1], 0.0, HEIGHT))
                x1, x2 = max(0.0, nx - w * 0.5), min(float(WIDTH), nx + w * 0.5)
                y1, y2 = max(0.0, ny - h), ny
                tid = tk["tid"]
                prev_pts = self.player_trails.get(tid, [])
                if prev_pts:
                    arr = np.asarray(prev_pts, dtype=np.float64)
                    warped = arr @ warp[:, :2].T + warp[:, 2]
                    prev_pts = [[float(wx), float(wy)] for wx, wy in warped]
                prev_pts.append([nx, ny])
                self.player_trails[tid] = prev_pts[-18:]
                self._last_center_by_tid[tid] = np.array([nx, ny], dtype=np.float64)
                next_prev.append({**tk, "box": np.array([x1, y1, x2, y2], dtype=np.float64)})
                players_out.append([
                    tid, tk["team"], tk["cls"],
                    round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                    None, None, round(tk["conf"], 2),
                ])
            self._prev_tracks = next_prev

        track_ms = (time.perf_counter() - t0) * 1000.0

        # 3. Non-blocking async NBJW calibration (tactical mode)
        calib_ms = 0.0
        t0 = time.perf_counter()
        w_960 = np.eye(3, dtype=np.float64)
        w_960[:2] = warp
        w_960[:2, 2] *= CALIB_SCALE
        self.cum_G = w_960 @ self.cum_G
        if abs(float(np.linalg.det(self.cum_G))) < 1e-3 or not np.isfinite(self.cum_G).all():
            self.cum_G = np.eye(3, dtype=np.float64)
            with self._calib_lock:
                self._calib_ref = None

        if self.mode == "tactical" and is_tactical_view:
            self._submit_calib(frame_idx, frame)
            with self._calib_lock:
                ref = self._calib_ref
            if ref is not None and ref[2] == self._calib_gen and (frame_idx - ref[0]) <= 24:
                try:
                    self.last_H = ref[1] @ np.linalg.inv(self.cum_G)
                    self.last_fov = _compute_fov_polygon(self.last_H)
                    self.last_pitch_lines = _reproject_pitch_lines(self.last_H)
                except np.linalg.LinAlgError:
                    self.last_H = None
                    self.last_fov = []
                    self.last_pitch_lines = []
            else:
                self.last_H = None
                self.last_fov = []
                self.last_pitch_lines = []
        elif not is_tactical_view:
            self.last_H = None
            self.last_fov = []
            self.last_pitch_lines = []
        calib_ms = (time.perf_counter() - t0) * 1000.0

        has_homo = self.mode == "tactical" and self.last_H is not None and is_tactical_view
        if has_homo:
            self._project_players_and_heat(players_out, self.last_H, accumulate_heat=True)

        # 4. Camera-compensated Ball Trail
        if self.ball_trail:
            arr = np.asarray([[pt[0], pt[1]] for pt in self.ball_trail], dtype=np.float64)
            warped = arr @ warp[:, :2].T + warp[:, 2]
            self.ball_trail = [[float(wx), float(wy), pt[2]] for (wx, wy), pt in zip(warped, self.ball_trail)]

        ball_xy: list[float] | None = None
        ball_pitch: list[float] | None = None
        ball_interp = False
        multi_ball = False

        if run_det:
            cands = []
            for b in balls:
                c = float(b[4])
                if c >= 0.15:
                    cands.append(((float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5, c))
            cands.sort(key=lambda z: -z[2])
            chosen = None
            if cands:
                if not self.ball_trail:
                    chosen = cands[0]
                else:
                    prev_x, prev_y = self.ball_trail[-1][0], self.ball_trail[-1][1]
                    for cx, cy, c in cands:
                        jump = math.hypot(cx - prev_x, cy - prev_y)
                        if jump <= 115.0 or c >= 0.28:
                            chosen = (cx, cy, c)
                            if jump > 115.0:
                                self.ball_trail.clear()
                            break
            if chosen is not None:
                bx, by, bc = chosen
                if self.ball_trail:
                    self.ball_vel = 0.5 * self.ball_vel + 0.5 * np.array([bx - self.ball_trail[-1][0], by - self.ball_trail[-1][1]])
                self.ball_trail.append([bx, by, 0])
                self.ball_gap = 0
                self._last_ball_conf = bc
                ball_xy = [round(bx, 1), round(by, 1)]
                for cx, cy, c in cands:
                    if c >= 0.36 and math.hypot(cx - bx, cy - by) >= 60.0:
                        multi_ball = True
                        break
            elif self.ball_trail and self.ball_gap < 4:
                self.ball_gap += 1
                nx = float(self.ball_trail[-1][0] + self.ball_vel[0])
                ny = float(self.ball_trail[-1][1] + self.ball_vel[1])
                if 0.0 <= nx < WIDTH and 0.0 <= ny < HEIGHT:
                    self.ball_trail.append([nx, ny, 1])
                    ball_xy = [round(nx, 1), round(ny, 1)]
                    ball_interp = True
                else:
                    self.ball_trail.clear()
            else:
                self.ball_trail.clear()
                self._last_ball_conf = 0.0
        elif self.ball_trail:
            # Odd frame smooth velocity step
            nx = float(self.ball_trail[-1][0] + 0.5 * self.ball_vel[0])
            ny = float(self.ball_trail[-1][1] + 0.5 * self.ball_vel[1])
            if 0.0 <= nx < WIDTH and 0.0 <= ny < HEIGHT:
                self.ball_trail.append([nx, ny, 1])
                ball_xy = [round(nx, 1), round(ny, 1)]
                ball_interp = True

        if len(self.ball_trail) > (5 if multi_ball else 22):
            self.ball_trail = self.ball_trail[-(5 if multi_ball else 22):]

        if has_homo and ball_xy is not None:
            bp = _project(self.last_H, np.float64([[ball_xy[0] * CALIB_SCALE, ball_xy[1] * CALIB_SCALE]]))[0]
            if math.isfinite(float(bp[0])) and math.isfinite(float(bp[1])) and -3.0 <= bp[0] <= PITCH_W + 3.0 and -3.0 <= bp[1] <= PITCH_H + 3.0:
                ball_pitch = [round(float(bp[0]), 1), round(float(bp[1]), 1)]

        # 5. Causal Spotlight (3/5 votes)
        if run_det:
            vote = None
            if is_tactical_view and ball_xy is not None and not ball_interp and not multi_ball:
                bx, by = ball_xy
                scored = []
                for p in players_out:
                    if p[2] not in (0, 1) or p[1] not in (0, 1):
                        continue
                    x1, y1, x2, y2 = p[3], p[4], p[5], p[6]
                    bh = max(y2 - y1, 25.0)
                    bw = x2 - x1
                    dx = max(0.0, abs(bx - (x1 + x2) * 0.5) - min(0.32 * bw, 0.15 * bh))
                    dy = abs(by - y2 + 0.045 * bh)
                    if p[2] == 1 and x1 <= bx <= x2 and y1 + 0.22 * bh <= by <= y2:
                        dy = min(dy, 0.13 * bh)
                    nd = math.hypot(dx, dy * 1.35) / bh
                    if nd < 0.55:
                        scored.append((nd, p[0], p[1]))
                scored.sort()
                if scored:
                    nd0, tid0, tm0 = scored[0]
                    if not any(tm != tm0 and nd - nd0 < 0.12 for nd, _, tm in scored[1:]):
                        vote = (tid0, tm0)
            self.holder_votes.append(vote)

        holder_id = -1
        holder_team = -1
        holder_trail: list[list[float]] = []
        valid_votes = [v for v in self.holder_votes if v is not None]
        if valid_votes:
            top_v = max(set(valid_votes), key=valid_votes.count)
            if valid_votes.count(top_v) >= 3:
                holder_id, holder_team = top_v
                holder_trail = [[round(pt[0], 1), round(pt[1], 1)] for pt in self.player_trails.get(holder_id, [])]

        # Fast JPEG q=72 encode for smooth live transport & compact 60-frame history (no frame.copy!)
        ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        if not ok:
            raise RuntimeError("cv2.imencode JPEG failed")
        jpg_bytes = jpg.tobytes()

        # Store compressed JPEG bytes instead of 2.76 MB raw BGR frame (45x less RAM & zero memcpy)
        self.history.append((frame_idx, media_time, jpg_bytes, [p[:] for p in players_out], ball_xy))
        self.inspect_pos = len(self.history) - 1

        now = time.perf_counter()
        if self._last_proc_t is not None:
            self._frame_times.append(now - self._last_proc_t)
        self._last_proc_t = now
        fps = (len(self._frame_times) / sum(self._frame_times)) if self._frame_times and sum(self._frame_times) > 0 else 0.0
        total_ms = (now - t_all) * 1000.0

        meta = {
            "frame_idx": int(frame_idx),
            "media_time": round(float(media_time), 2),
            "mode": self.mode,
            "detector": det_name,
            "gpu": HUB.device_name,
            "fps": round(float(fps), 1),
            "yolo_ms": round(float(yolo_ms), 1),
            "track_ms": round(float(track_ms), 1),
            "calib_ms": round(float(calib_ms), 1),
            "total_ms": round(float(total_ms), 1),
            "processed": int(self.processed),
            "scene_cuts": int(self.scene_cuts),
            "scene_cut": bool(scene_cut),
            "is_tactical_view": bool(is_tactical_view),
            "grass_ratio": round(float(grass_ratio), 2),
            "team_ready": self.team_clf.ready,
            "team_samples": len(self.team_clf.samples),
            "team_target": 24,
            "team_manual": bool(self.team_clf.manual_locked),
            "kit_hex": self.team_clf.kit_hex,
            "defend_side": self.defend_side,
            "has_homography": bool(has_homo),
            "fov": self.last_fov if has_homo else [],
            "pitch_lines": self.last_pitch_lines if has_homo else [],
            "players": players_out,
            "ball_xy": ball_xy,
            "ball_conf": round(float(self._last_ball_conf), 2) if ball_xy is not None else 0.0,
            "ball_pitch": ball_pitch,
            "ball_interp": bool(ball_interp),
            "ball_trail": [[round(p[0], 1), round(p[1], 1), int(p[2])] for p in self.ball_trail],
            "multi_ball": bool(multi_ball),
            "holder_id": int(holder_id),
            "holder_team": int(holder_team),
            "holder_trail": holder_trail,
            "heatmap": self.heat_u8 if self.mode == "tactical" else None,
            "interpolated_frame": not run_det,
            "inspected": False,
            "buffer_index": len(self.history),
            "buffer_total": len(self.history),
        }
        return jpg.tobytes(), meta

    def pick_teams(
        self,
        frame_idx: int | None,
        box_a: list[float],
        box_b: list[float],
    ) -> tuple[bytes, dict] | None:
        """Lock Team A & Team B kit colors from 2 user-clicked player boxes on a paused frame."""
        if not self.history:
            raise ValueError("Chưa có khung hình trong bộ nhớ để chấm màu.")
        pos = self.inspect_pos
        if frame_idx is not None:
            best_pos = len(self.history) - 1
            best_diff = 10**9
            for idx_h, entry in enumerate(self.history):
                diff = abs(int(entry[0]) - int(frame_idx))
                if diff < best_diff:
                    best_diff = diff
                    best_pos = idx_h
            pos = best_pos
        pos = max(0, min(len(self.history) - 1, pos))
        _, _, jpg_hist, _, _ = self.history[pos]
        frame = cv2.imdecode(np.frombuffer(jpg_hist, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Không giải mã được khung hình đã lưu.")

        empty = np.empty((0, 4), dtype=np.float64)
        ext_a = _extract_live_jersey(frame, np.array(box_a, dtype=np.float64), empty)
        ext_b = _extract_live_jersey(frame, np.array(box_b, dtype=np.float64), empty)
        if ext_a is None or ext_b is None:
            raise ValueError("Không trích được màu áo từ hộp đã chọn, hãy chọn cầu thủ rõ hơn.")

        feat_a, bgr_a, _ = ext_a
        feat_b, bgr_b, _ = ext_b
        self.team_clf.set_manual_centers(feat_a, bgr_a, feat_b, bgr_b)
        return self.inspect_at(delta=None, target_frame_idx=int(self.history[pos][0]))

    @torch.inference_mode()
    def inspect_at(self, delta: int | None = None, target_frame_idx: int | None = None) -> tuple[bytes, dict] | None:
        """Run 100% real GPU YOLO + exact NBJW on paused/stepped history frame (HD JPEG q=92)."""
        if not self.history:
            return None
        if target_frame_idx is not None:
            best_pos = len(self.history) - 1
            best_diff = 10**9
            for pos, entry in enumerate(self.history):
                diff = abs(int(entry[0]) - int(target_frame_idx))
                if diff < best_diff:
                    best_diff = diff
                    best_pos = pos
            self.inspect_pos = best_pos
        elif delta is None:
            self.inspect_pos = len(self.history) - 1
        else:
            self.inspect_pos = max(0, min(len(self.history) - 1, self.inspect_pos + int(delta)))

        frame_idx, media_time, jpg_hist, snap_players, _ = self.history[self.inspect_pos]
        frame = cv2.imdecode(np.frombuffer(jpg_hist, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return None
        small_hsv = cv2.cvtColor(cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
        grass_ratio = float(((small_hsv[:, :, 0] >= 26) & (small_hsv[:, :, 0] <= 92) & (small_hsv[:, :, 1] >= 35) & (small_hsv[:, :, 2] >= 30)).mean())
        is_tactical_view = grass_ratio >= 0.17

        boxes_np, yolo_ms, det_name = self._run_yolo(frame)
        if HUB.get_reid() is not None:
            det_name = f"{det_name} + ReID"
        people, balls = _filter_people_detections(frame, boxes_np, conf_min=0.24)

        # Match fresh detections to snapshot IDs via IoU without mutating live tracker
        matched_snap: dict[int, list] = {}
        if len(people) and snap_players:
            snap_boxes = np.array([[p[3], p[4], p[5], p[6]] for p in snap_players], dtype=np.float64)
            ov = iou(people[:, :4].astype(np.float64), snap_boxes)
            used_s: set[int] = set()
            order = np.argsort(-ov.max(axis=1))
            for i in order:
                j = int(ov[i].argmax())
                if ov[i, j] >= 0.40 and j not in used_s:
                    used_s.add(j)
                    matched_snap[int(i)] = snap_players[j]

        players_out: list[list] = []
        tmp_id = -1
        for i in range(len(people)):
            x1, y1, x2, y2, conf, c_idx = [float(v) for v in people[i, :6]]
            orig_cls = int(c_idx)
            if i in matched_snap:
                sp = matched_snap[i]
                tid, team = int(sp[0]), int(sp[1])
                if orig_cls == 0 and self.team_clf.ready and is_tactical_view:
                    others = np.delete(people[:, :4], i, axis=0) if len(people) > 1 else np.empty((0, 4))
                    ext = _extract_live_jersey(frame, people[i, :4], others)
                    if ext is not None and (self.team_clf.manual_locked or not ext[2] or team == -1):
                        team = self.team_clf.predict_instant(ext[0])
            else:
                tid = tmp_id
                tmp_id -= 1
                team = -1
                if orig_cls == 0 and self.team_clf.ready and is_tactical_view:
                    others = np.delete(people[:, :4], i, axis=0) if len(people) > 1 else np.empty((0, 4))
                    ext = _extract_live_jersey(frame, people[i, :4], others)
                    if ext is not None:
                        team = self.team_clf.predict_instant(ext[0])
            players_out.append([tid, team, orig_cls, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), None, None, round(conf, 2)])

        # Exact synchronous NBJW on paused frame (even if in fast mode!)
        t_cal = time.perf_counter()
        H_exact = None
        if is_tactical_view:
            small = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_LINEAR)
            H_exact = HUB.solve_nbjw_sync(small[:, :, ::-1].copy())
        calib_ms = (time.perf_counter() - t_cal) * 1000.0

        has_homo = H_exact is not None
        fov = _compute_fov_polygon(H_exact) if has_homo else []
        pitch_lines = _reproject_pitch_lines(H_exact) if has_homo else []
        if has_homo:
            self._project_players_and_heat(players_out, H_exact, accumulate_heat=False)

        ball_xy = None
        ball_conf = 0.0
        ball_pitch = None
        multi_ball = False
        if len(balls):
            order = np.argsort(-balls[:, 4])
            top_b = balls[order[0]]
            if float(top_b[4]) >= 0.12:
                bx = (float(top_b[0]) + float(top_b[2])) * 0.5
                by = (float(top_b[1]) + float(top_b[3])) * 0.5
                ball_xy = [round(bx, 1), round(by, 1)]
                ball_conf = round(float(top_b[4]), 2)
                for idx2 in order[1:]:
                    b2 = balls[idx2]
                    if float(b2[4]) >= 0.36 and math.hypot((b2[0] + b2[2]) * 0.5 - bx, (b2[1] + b2[3]) * 0.5 - by) >= 60.0:
                        multi_ball = True
                        break
                if has_homo:
                    bp = _project(H_exact, np.float64([[bx * CALIB_SCALE, by * CALIB_SCALE]]))[0]
                    if math.isfinite(float(bp[0])) and math.isfinite(float(bp[1])) and -3.0 <= bp[0] <= PITCH_W + 3.0 and -3.0 <= bp[1] <= PITCH_H + 3.0:
                        ball_pitch = [round(float(bp[0]), 1), round(float(bp[1]), 1)]

        ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise RuntimeError("cv2.imencode HD JPEG failed")

        meta = {
            "frame_idx": int(frame_idx),
            "media_time": round(float(media_time), 2),
            "mode": self.mode,
            "detector": det_name,
            "gpu": HUB.device_name,
            "fps": 0.0,
            "yolo_ms": round(float(yolo_ms), 1),
            "track_ms": 0.0,
            "calib_ms": round(float(calib_ms), 1),
            "total_ms": round(float(yolo_ms + calib_ms), 1),
            "processed": int(self.processed),
            "scene_cuts": int(self.scene_cuts),
            "scene_cut": False,
            "is_tactical_view": bool(is_tactical_view),
            "grass_ratio": round(float(grass_ratio), 2),
            "team_ready": self.team_clf.ready,
            "team_samples": len(self.team_clf.samples),
            "team_target": 24,
            "team_manual": bool(self.team_clf.manual_locked),
            "kit_hex": self.team_clf.kit_hex,
            "defend_side": self.defend_side,
            "has_homography": bool(has_homo),
            "fov": fov,
            "pitch_lines": pitch_lines,
            "players": players_out,
            "ball_xy": ball_xy,
            "ball_conf": ball_conf,
            "ball_pitch": ball_pitch,
            "ball_interp": False,
            "ball_trail": [ball_xy + [0]] if ball_xy else [],
            "multi_ball": bool(multi_ball),
            "holder_id": -1,
            "holder_team": -1,
            "holder_trail": [],
            "heatmap": self.heat_u8 if (self.mode == "tactical" or has_homo) else None,
            "interpolated_frame": False,
            "inspected": True,
            "buffer_index": int(self.inspect_pos + 1),
            "buffer_total": len(self.history),
        }
        return jpg.tobytes(), meta
