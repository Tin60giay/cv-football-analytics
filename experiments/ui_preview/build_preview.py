"""Build compact real-data bundle for outputs/ui_preview/index.html.

Read-only inputs:
- outputs/tactics4/players.csv
- outputs/possession_v3/{clip}.csv
- outputs/possession_v3/events.csv
- outputs/ablation7/gmc{clip}.npy

Writes:
- outputs/ui_preview/data.js (`const PREVIEW_DATA = ...;`)

Run from project root:
    .venv\\Scripts\\python.exe experiments\\ui_preview\\build_preview.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

# Clip order MUST match outputs/ball_trail/Source.mp4 and outputs/ball_trail/tracks.js
CLIPS: list[tuple[int, int]] = [
    (151, 178),
    (157, 369),
    (163, 394),
    (170, 205),
    (136, 275),
    (139, 65),
    (145, 340),
]
SCALE = 2.0 / 3.0  # 1920x1080 -> 1280x720
DEAD_STATES = {"restart", "boundary", "multiple"}
LIVE_OTHER_STATES = {"free", "pass", "duel", "carry", "brief", "fast", "smooth"}
HEAT_W, HEAT_H = 52, 34
PITCH_W, PITCH_H = 105.0, 68.0


def finite_round(val: object, digits: int = 1) -> float | None:
    try:
        f = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits)


def clip_poly(poly: list[tuple[float, float]], a: float, b: float, c: float) -> list[tuple[float, float]]:
    """Sutherland-Hodgman clip keeping half-plane a*x + b*y + c >= 0."""
    out: list[tuple[float, float]] = []
    if not poly:
        return out
    n = len(poly)
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        v1 = a * p1[0] + b * p1[1] + c
        v2 = a * p2[0] + b * p2[1] + c
        in1 = v1 >= 0.0
        in2 = v2 >= 0.0
        if in1:
            out.append(p1)
        if in1 != in2:
            denom = v1 - v2
            if abs(denom) > 1e-12:
                t = v1 / denom
                out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
    return out


def compute_fov_polygons(H_path: Path) -> list[list[list[float]]]:
    """Project 960x540 camera frustum onto 105x68m pitch for each frame."""
    Hs = np.load(H_path)
    assert Hs.shape == (750, 3, 3), f"bad H shape {Hs.shape} in {H_path}"
    sample_pts = [
        (480.0, 400.0),
        (480.0, 300.0),
        (480.0, 500.0),
        (240.0, 400.0),
        (720.0, 400.0),
    ]
    fov_out: list[list[list[float]]] = []
    for f in range(750):
        H = Hs[f]
        if not np.isfinite(H).all() or abs(float(np.linalg.det(H))) < 1e-12:
            fov_out.append([])
            continue
        try:
            Hi = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            fov_out.append([])
            continue
        w_sign = 0.0
        for su, sv in sample_pts:
            p = H @ np.array([su, sv, 1.0])
            if abs(float(p[2])) <= 1e-8:
                continue
            pt = p[:2] / p[2]
            s = float(np.sign(Hi[2, 0] * pt[0] + Hi[2, 1] * pt[1] + Hi[2, 2]))
            if s != 0.0:
                w_sign = s
                break
        if w_sign == 0.0:
            fov_out.append([])
            continue
        Hi = Hi * w_sign
        poly: list[tuple[float, float]] = [
            (0.0, 0.0),
            (PITCH_W, 0.0),
            (PITCH_W, PITCH_H),
            (0.0, PITCH_H),
        ]
        planes = [
            (float(Hi[2, 0]), float(Hi[2, 1]), float(Hi[2, 2]) - 1e-4),
            (float(Hi[0, 0]), float(Hi[0, 1]), float(Hi[0, 2])),
            (float(960.0 * Hi[2, 0] - Hi[0, 0]), float(960.0 * Hi[2, 1] - Hi[0, 1]), float(960.0 * Hi[2, 2] - Hi[0, 2])),
            (float(Hi[1, 0]), float(Hi[1, 1]), float(Hi[1, 2])),
            (float(540.0 * Hi[2, 0] - Hi[1, 0]), float(540.0 * Hi[2, 1] - Hi[1, 1]), float(540.0 * Hi[2, 2] - Hi[1, 2])),
        ]
        for a, b, c in planes:
            poly = clip_poly(poly, a, b, c)
            if not poly:
                break
        if len(poly) >= 3:
            fov_out.append([[round(float(x), 1), round(float(y), 1)] for x, y in poly])
        else:
            fov_out.append([])
    return fov_out


def filter_players_round7(
    p_clip: pd.DataFrame,
    r7: pd.DataFrame,
    poss: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Apply Round 7 roles/automatic GK teams and drop referees/unassigned tracks."""
    holder_pairs = {
        (int(r.frame), int(r.holder))
        for r in poss.itertuples(index=False)
        if str(r.state) == "control" and pd.notna(r.holder)
    }

    # Compute predominantly_referee track IDs in r7
    cls_counts = r7.groupby(["track_id", "cls"]).size().unstack(fill_value=0)
    totals_r7 = cls_counts.sum(axis=1)
    ref_counts = cls_counts["referee"] if "referee" in cls_counts.columns else pd.Series(0, index=cls_counts.index)
    gk_counts = cls_counts["goalkeeper"] if "goalkeeper" in cls_counts.columns else pd.Series(0, index=cls_counts.index)
    predom_ref = set(
        cls_counts.index[
            ((ref_counts / totals_r7) >= 0.65) & ((gk_counts / totals_r7) < 0.10)
        ].astype(int)
    )

    merged = p_clip.merge(
        r7[["frame", "track_id", "cls", "team", "keep"]],
        on=["frame", "track_id"],
        how="left",
        suffixes=("", "_r7"),
    )
    merged["cls"] = merged["cls_r7"].fillna(merged["cls"]).astype(str)
    merged["team"] = merged["team_r7"].fillna(merged["team"]).astype(int)
    keep_series = merged["keep"].fillna(True).astype(bool)

    before_n = len(merged)
    is_holder = pd.Series(
        [(int(f), int(t)) in holder_pairs for f, t in zip(merged["frame"], merged["track_id"])],
        index=merged.index,
    )
    drop_mask = (
        (~keep_series)
        | (merged["cls"] == "referee")
        | (merged["track_id"].astype(int).isin(predom_ref))
        | (merged["team"] == -1)
    )
    cleaned = merged[(~drop_mask) | is_holder].drop(columns=["cls_r7", "team_r7", "keep"]).copy()
    dropped_n = before_n - len(cleaned)
    return cleaned, dropped_n


def infer_defend_side(clip_players: pd.DataFrame) -> dict[str, int]:
    """Return {"0": 0|1, "1": 0|1} where 0 = defends left (x=0), 1 = defends right (x=105)."""
    valid = clip_players[clip_players["x_m"].notna() & np.isfinite(clip_players["x_m"])]
    gk = valid[valid["cls"] == "goalkeeper"]

    gk_x: dict[int, float] = {}
    for t in (0, 1):
        sub = gk[gk["team"] == t]
        if len(sub) >= 30:
            gk_x[t] = float(sub["x_m"].median())

    if len(gk_x) == 2:
        t0_left = gk_x[0] < gk_x[1]
    elif 0 in gk_x:
        t0_left = gk_x[0] < (PITCH_W / 2.0)
    elif 1 in gk_x:
        t0_left = gk_x[1] >= (PITCH_W / 2.0)
    else:
        t0_sub = valid[(valid["team"] == 0) & (valid["cls"] != "goalkeeper")]
        t1_sub = valid[(valid["team"] == 1) & (valid["cls"] != "goalkeeper")]
        m0 = float(t0_sub["x_m"].median()) if len(t0_sub) else PITCH_W / 2.0
        m1 = float(t1_sub["x_m"].median()) if len(t1_sub) else PITCH_W / 2.0
        t0_left = m0 <= m1

    return {"0": 0 if t0_left else 1, "1": 1 if t0_left else 0}


def compute_heatmap(clip_players: pd.DataFrame) -> dict[str, list[int]]:
    """Precompute compact smoothed 52x34 density grids (0..255 ints) per team."""
    kernel = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64)
    kernel /= kernel.sum()
    result: dict[str, list[int]] = {}
    for t in (0, 1):
        sub = clip_players[
            (clip_players["team"] == t)
            & (clip_players["cls"] != "goalkeeper")
            & clip_players["x_m"].notna()
            & clip_players["y_m"].notna()
        ]
        grid = np.zeros((HEAT_H, HEAT_W), dtype=np.float64)
        if len(sub):
            xs = sub["x_m"].to_numpy(dtype=np.float64)
            ys = sub["y_m"].to_numpy(dtype=np.float64)
            mask = np.isfinite(xs) & np.isfinite(ys) & (xs >= 0) & (xs <= PITCH_W) & (ys >= 0) & (ys <= PITCH_H)
            xs, ys = xs[mask], ys[mask]
            ix = np.clip((xs / PITCH_W * HEAT_W).astype(int), 0, HEAT_W - 1)
            iy = np.clip((ys / PITCH_H * HEAT_H).astype(int), 0, HEAT_H - 1)
            np.add.at(grid, (iy, ix), 1.0)

        # Separable Gaussian-like smoothing (applied twice for smooth visual)
        for _ in range(2):
            tmp = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), 1, grid)
            grid = np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="same"), 0, tmp)

        max_val = float(grid.max())
        if max_val > 0:
            norm = np.sqrt(grid / max_val) * 255.0
            result[str(t)] = [int(round(v)) for v in norm.ravel()]
        else:
            result[str(t)] = [0] * (HEAT_W * HEAT_H)
    return result


def derive_passes(
    poss_df: pd.DataFrame,
    player_lookup: dict[tuple[int, int], tuple[float, float, float | None, float | None, int]],
) -> list[list[object]]:
    """Derive conservative pass candidates from possession_v3 control transitions.

    Each returned pass item:
      [f_start, f_end, from_id, to_id, from_team, to_team, sx, sy, ex, ey, sx_m, sy_m, ex_m, ey_m, same_team]
    where sx/sy/ex/ey are in 1280x720 screen space (player foot anchor).
    """
    states = poss_df["state"].astype(str).tolist()
    holders = poss_df["holder"].to_numpy()
    teams = poss_df["team"].to_numpy()

    runs: list[dict[str, object]] = []
    i = 0
    n = len(states)
    while i < n:
        if states[i] == "control" and pd.notna(holders[i]):
            hid = int(holders[i])
            tm = int(teams[i]) if pd.notna(teams[i]) else -1
            start = i
            j = i + 1
            while j < n and states[j] == "control" and pd.notna(holders[j]) and int(holders[j]) == hid:
                j += 1
            runs.append({"start": start, "end": j - 1, "id": hid, "team": tm})
            i = j
        else:
            i += 1

    passes: list[list[object]] = []
    for a, b in zip(runs, runs[1:]):
        if a["id"] == b["id"]:
            continue
        f_start = int(a["end"])
        f_end = int(b["start"])
        gap = f_end - f_start
        if gap < 6 or gap > 90:
            continue
        # Block passes crossing dead-ball / multi-ball windows
        if any(states[k] in DEAD_STATES for k in range(f_start, f_end + 1)):
            continue
        from_id = int(a["id"])
        to_id = int(b["id"])
        p_from = player_lookup.get((f_start, from_id))
        p_to = player_lookup.get((f_end, to_id))
        if p_from is None or p_to is None:
            continue
        sx, sy, sx_m, sy_m, ft = p_from
        ex, ey, ex_m, ey_m, tt = p_to
        from_team = ft if ft in (0, 1) else int(a["team"])
        to_team = tt if tt in (0, 1) else int(b["team"])
        if from_team not in (0, 1) or to_team not in (0, 1):
            continue

        both_pitch = sx_m is not None and sy_m is not None and ex_m is not None and ey_m is not None
        if both_pitch:
            dist_m = math.hypot(ex_m - sx_m, ey_m - sy_m)  # type: ignore[operator]
            if dist_m < 4.5:
                continue
        else:
            dist_px = math.hypot(ex - sx, ey - sy)
            if dist_px < 85.0:
                continue

        same_team = 1 if from_team == to_team else 0
        passes.append([
            f_start,
            f_end,
            from_id,
            to_id,
            from_team,
            to_team,
            round(sx, 1),
            round(sy, 1),
            round(ex, 1),
            round(ey, 1),
            sx_m,
            sy_m,
            ex_m,
            ey_m,
            same_team,
        ])
    return passes


def build() -> None:
    out_dir = Path("outputs/ui_preview")
    out_dir.mkdir(parents=True, exist_ok=True)

    players_all = pd.read_csv("outputs/tactics4/players.csv")
    events_df = pd.read_csv("outputs/possession_v3/events.csv")

    clips_out: list[dict[str, object]] = []
    totals = {
        "frames": 0,
        "detected": 0,
        "interpolated": 0,
        "lost": 0,
        "control": 0,
        "live_other": 0,
        "dead": 0,
        "homography_frames": 0,
        "both_teams_4plus": 0,
        "passes": 0,
    }

    for clip_id, hl_start in CLIPS:
        p_clip = players_all[players_all["clip"] == clip_id].copy()
        poss = pd.read_csv(f"outputs/possession_v3/{clip_id}.csv")
        r7 = pd.read_csv(f"outputs/round7/M{clip_id}_segments.csv")
        gmc = np.load(f"outputs/ablation7/gmc{clip_id}.npy")
        assert len(poss) == 750, f"clip {clip_id}: expected 750 rows, got {len(poss)}"
        assert gmc.shape == (750, 2, 3), f"clip {clip_id}: bad gmc shape {gmc.shape}"

        p_clip, dropped_n = filter_players_round7(p_clip, r7, poss)
        fov_out = compute_fov_polygons(Path(f"outputs/tactics4/{clip_id}_H.npy"))
        valid_fov = sum(1 for poly in fov_out if len(poly) >= 3)

        # Per-frame players list & fast lookup for pass derivation
        players_by_frame: list[list[list[object]]] = [[] for _ in range(750)]
        player_lookup: dict[tuple[int, int], tuple[float, float, float | None, float | None, int]] = {}
        homo_frames = 0
        both_4plus = 0

        # Vectorized extraction for speed & cleanliness
        frames_col = p_clip["frame"].to_numpy(dtype=int)
        tids_col = p_clip["track_id"].to_numpy(dtype=int)
        teams_col = p_clip["team"].to_numpy(dtype=int)
        cls_col = p_clip["cls"].astype(str).to_numpy()
        x1_col = p_clip["x1"].to_numpy(dtype=np.float64) * SCALE
        y1_col = p_clip["y1"].to_numpy(dtype=np.float64) * SCALE
        x2_col = p_clip["x2"].to_numpy(dtype=np.float64) * SCALE
        y2_col = p_clip["y2"].to_numpy(dtype=np.float64) * SCALE
        xm_col = p_clip["x_m"].to_numpy(dtype=np.float64)
        ym_col = p_clip["y_m"].to_numpy(dtype=np.float64)

        frame_has_xm = [False] * 750
        t0_out = [0] * 750
        t1_out = [0] * 750

        for idx in range(len(p_clip)):
            f = int(frames_col[idx])
            if f < 0 or f >= 750:
                continue
            tid = int(tids_col[idx])
            tm = int(teams_col[idx])
            role = 1 if cls_col[idx] == "goalkeeper" else 0
            x1 = round(float(x1_col[idx]), 1)
            y1 = round(float(y1_col[idx]), 1)
            x2 = round(float(x2_col[idx]), 1)
            y2 = round(float(y2_col[idx]), 1)
            xm = round(float(xm_col[idx]), 1) if math.isfinite(xm_col[idx]) else None
            ym = round(float(ym_col[idx]), 1) if math.isfinite(ym_col[idx]) else None
            players_by_frame[f].append([tid, tm, role, x1, y1, x2, y2, xm, ym])
            player_lookup[(f, tid)] = ((x1 + x2) * 0.5, y2, xm, ym, tm)
            if xm is not None and ym is not None:
                frame_has_xm[f] = True
                if role == 0:
                    if tm == 0:
                        t0_out[f] += 1
                    elif tm == 1:
                        t1_out[f] += 1

        homo_frames = sum(frame_has_xm)
        both_4plus = sum(1 for f in range(750) if t0_out[f] >= 4 and t1_out[f] >= 4)

        # Per-frame possession tuple:
        # [state, holder_id_or_-1, team_int, ball_xm_or_null, ball_ym_or_null, multi, interp, ball_valid]
        poss_rows: list[list[object]] = []
        detected = interpolated = lost = 0
        control = live_other = dead = 0

        for row in poss.itertuples(index=False):
            st = str(row.state)
            hid = int(row.holder) if pd.notna(row.holder) else -1
            tm = int(row.team) if pd.notna(row.team) else -1
            bx_valid = 1 if (pd.notna(row.ball_x) and math.isfinite(float(row.ball_x))) else 0
            bxm = finite_round(row.ball_pitch_x, 1)
            bym = finite_round(row.ball_pitch_y, 1)
            if bxm is not None and (bxm < -5.0 or bxm > PITCH_W + 5.0):
                bxm = bym = None
            if bym is not None and (bym < -5.0 or bym > PITCH_H + 5.0):
                bxm = bym = None
            multi = int(bool(row.multi))
            interp = int(bool(float(row.interpolated) > 0.5)) if pd.notna(row.interpolated) else 0

            if bx_valid:
                if interp:
                    interpolated += 1
                else:
                    detected += 1
            else:
                lost += 1

            if st == "control":
                control += 1
            elif st in LIVE_OTHER_STATES:
                live_other += 1
            else:
                dead += 1

            poss_rows.append([st, hid, tm, bxm, bym, multi, interp, bx_valid])

        # GMC scaled for 1280x720 (translation column only)
        gmc_out: list[list[float]] = []
        for f in range(750):
            m = gmc[f]
            if not np.isfinite(m).all():
                gmc_out.append([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
            else:
                gmc_out.append([
                    round(float(m[0, 0]), 6),
                    round(float(m[0, 1]), 6),
                    round(float(m[0, 2]) * SCALE, 3),
                    round(float(m[1, 0]), 6),
                    round(float(m[1, 1]), 6),
                    round(float(m[1, 2]) * SCALE, 3),
                ])

        defend_side = infer_defend_side(p_clip)
        passes = derive_passes(poss, player_lookup)
        heatmap = compute_heatmap(p_clip)

        # Merge possession_v3 events with derived pass candidates
        ev_list: list[dict[str, object]] = []
        sub_ev = events_df[events_df["clip"] == clip_id]
        for row in sub_ev.itertuples(index=False):
            ev_list.append({
                "type": str(row.reason),
                "start": int(row.start),
                "end": int(row.last),
                "label": {
                    "restart": "Restart / bóng chết",
                    "boundary": "Ngoài biên / gần biên",
                    "multiple": "Nhiều ứng viên bóng",
                }.get(str(row.reason), str(row.reason)),
            })
        for p in passes:
            ev_list.append({
                "type": "pass",
                "start": int(p[0]),
                "end": int(p[1]),
                "from": int(p[2]),
                "to": int(p[3]),
                "team": int(p[4]),
                "sameTeam": bool(p[14]),
                "label": f"Ứng viên chuyền #{p[2]} → #{p[3]}" + ("" if p[14] else " (đổi đội)"),
            })
        ev_list.sort(key=lambda e: (int(e["start"]), 0 if e["type"] != "pass" else 1))

        stats = {
            "frames": 750,
            "detected": detected,
            "interpolated": interpolated,
            "lost": lost,
            "control": control,
            "live_other": live_other,
            "dead": dead,
            "homography_frames": homo_frames,
            "both_teams_4plus": both_4plus,
            "passes": len(passes),
        }
        for k, v in stats.items():
            totals[k] += v

        clips_out.append({
            "clip": clip_id,
            "start": hl_start,
            "defendSide": defend_side,
            "stats": stats,
            "players": players_by_frame,
            "poss": poss_rows,
            "gmc": gmc_out,
            "fov": fov_out,
            "passes": passes,
            "events": ev_list,
            "heatmap": heatmap,
        })
        print(
            f"clip {clip_id}: det={detected} interp={interpolated} lost={lost} "
            f"ctrl={control} homo={homo_frames} fov={valid_fov} dropped={dropped_n} "
            f"both4+={both_4plus} passes={len(passes)} defend={defend_side}"
        )

    payload = {
        "version": 1,
        "pitch": {"width": PITCH_W, "height": PITCH_H, "heatW": HEAT_W, "heatH": HEAT_H},
        "totals": totals,
        "clips": clips_out,
    }
    text = "const PREVIEW_DATA=" + json.dumps(payload, separators=(",", ":"), allow_nan=False) + ";"
    out_path = out_dir / "data.js"
    out_path.write_text(text, encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"wrote {out_path} ({size_mb:.2f} MB) | total control={totals['control']}")


if __name__ == "__main__":
    build()
