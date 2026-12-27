# CV Football Analytics

Dual-path broadcast football video analytics combining a high-accuracy **offline multi-object tracking and tactical mapping pipeline** (`V8 YOLO26m + C+V`, NBJW 2D homography, KI ball tracking, Possession V3) with a **real-time TensorRT 10.16 FP16 GPU studio** for live YouTube and local MP4 streams.

## Quick Links

| Resource | Link | Description |
|---|---|---|
| **Live Interactive Web Demo** | [**tin60giay.github.io/cv-football-analytics**](https://tin60giay.github.io/cv-football-analytics/) | 4-theme football analytics dashboard across 7 SoccerNet clips (5,250 frames), runs directly in the browser |
| **Reference Video (42s)** | [**outputs/ball_trail/Highlights.mp4**](outputs/ball_trail/Highlights.mp4) | Broadcast 2D ball trail highlights (25 FPS, 2× close-up inset, multi-ball alerts) |
| **7-Clip Source Feed (3m30s)** | [**outputs/ui_preview/Source_web.mp4**](outputs/ui_preview/Source_web.mp4) | Web-optimized H.264 feed powering the online dashboard |
| **Weights & HD Videos** | [**GitHub Release v1.0.0**](https://github.com/Tin60giay/cv-football-analytics/releases/tag/v1.0.0) | Pretrained `V7`, `V8`, `Sports OSNet x1.0` weights and full-resolution demo videos |

![Dual-Path Architecture](assets/figures/fig01_architecture.png)

---

## Key Verified Results

### Offline Pipeline (`V8 YOLO26m + C+V` Default)
- **Player Tracking Ablation (`3 detectors × 24 configs × 7 clips`):** BoT-SORT + Sports OSNet x1.0 + GTA-Link + offline Team Voting (`C+V`) lifts V8 `IDF1` from **`64.78% → 81.37%`** on Game 9 (`151, 157, 163, 170`) and **`68.81% → 77.86%`** on Game 8 (`136, 139, 145`), reaching **`99.56% / 94.99%`** team accuracy.
  - Controls (`C+V`): `YOLO11m` achieves `78.23% / 80.87%` IDF1; lightweight `V7 YOLO11s` achieves `75.70% / 73.75%` IDF1.
  - Locked parameters: [`configs/ablation7_selected.json`](configs/ablation7_selected.json) · Results: [`outputs/ablation7/report.md`](outputs/ablation7/report.md)
- **Small-Object Ball Tracking (`10 models × 5,250 HD frames, 4,990 GT boxes`):** Single-detector V8 achieves **`51.35%`** box AP50; **KI fusion (`Boxer + V8` with Viterbi)** reaches **`79.90%`** center-distance F1 (8 px) and **`92.74%`** 2D trajectory coverage (`4,629` observed + `240` interpolated).
  - Details: [`outputs/ball_review/full19/report.md`](outputs/ball_review/full19/report.md) · [`outputs/boxer20/report.md`](outputs/boxer20/report.md) · [`outputs/ball_trail/report.md`](outputs/ball_trail/report.md)
- **Pitch Localization & Role Integrity (`SoccerNet GSR 2024 Valid`):** NBJW single-view homography achieves **`0.74 m`** median error across `22,550` matched pairs (`88.86% ≤ 2 m`; `68.05%` across all `29,444` valid GT) and **`78.98%`** mean team heatmap overlap (`93.07%` oracle ceiling).
  - Round 6 track-level role consensus reduces player→referee errors from `4,866 → 43` (`SNGS-052`) and `3,855 → 0` (`SNGS-051`).
  - Round 7 automatic goalkeeper segmentation lifts F1 from `76.06% → 95.45%` across `16` clips (`12,000` frames).
  - Details: [`outputs/tactics4/report.md`](outputs/tactics4/report.md) · [`outputs/bench5/report.md`](outputs/bench5/report.md) · [`outputs/round6/report.md`](outputs/round6/report.md) · [`outputs/round7/report.md`](outputs/round7/report.md)
- **Possession V3:** Macro-F1 improves from `61.08% → 65.89%` (Game 9) and `42.37% → 50.35%` (Game 8), cutting dead-ball false team assignments from **`29 → 4`** (out of `90` AI-reviewed checkpoints).
  - Details: [`outputs/possession_v3/report.md`](outputs/possession_v3/report.md)

### Real-Time GPU Studio (`RTX 4060 Laptop · TensorRT 10.16 FP16`)
| Model | PyTorch FP16 | TensorRT FP16 | Speedup | Parity |
|---|---:|---:|---:|---|
| **V7 · YOLO11s (`544×960`)** | `23.32 ms` | **`12.48 ms`** | **`1.87×`** | people `-0.1%`, ball `+0.0%` |
| **V8 · YOLO26m (`736×1280`)** | `41.78 ms` | **`21.03 ms`** | **`1.99×`** | people `+0.1%`, ball `+0.0%` |
| **Sports OSNet x1.0 ReID (16 crops)** | `28.89 ms` | **`10.40 ms`** | **`2.78×`** | **`0.99986`** mean cosine sim |

- Live WebSocket throughput: **`23.8 FPS`** (`V7 · TRT FP16` fast live) · **`19.1 FPS`** (`V7 · TRT FP16 + OSNet TRT ReID` active)
- Key optimizations: `0.5 ms` phase-correlation GMC, pure-NumPy 6D Lab + BGR grass-mask jersey clustering (`0.29 ms`), asynchronous NBJW calibration thread, kit-matched player rings, Freeze-Frame Inspector (`Space` / `←` / `→`), and 2-click manual kit locking.

![Unified Web Studio](assets/figures/fig10_web_studio.png)

---

## Repository Structure

```text
.
├── assets/                     # Curated technical figures and diagnostic previews
├── configs/                    # Locked tracking & BoT-SORT configuration files
├── evaluation/                 # Saved-prediction auditing & overlay preview tools
├── experiments/
│   ├── ablation7/              # 3 detectors × 24 configs tracking ablation
│   ├── ball_trail/             # 2D camera-compensated ball trail renderer
│   ├── bench5/                 # SoccerNet GSR 2024 metric pitch validation
│   ├── possession_v3/          # Dead-ball & multi-ball gated Possession V3
│   ├── realtime_bench/         # Causal vs. Near-RT vs. Offline latency benchmark
│   ├── round6/ .. round12/     # Role consensus, auto-GK & ID-repair studies
│   ├── tactics4/               # NBJW homography, team shape & heatmap pipeline
│   └── youtube_live/           # FastAPI + TensorRT FP16 live tracking backend
├── outputs/
│   ├── ui_preview/             # Unified 4-theme Web Studio (GitHub Pages root)
│   ├── ablation7/              # Ablation tables & interactive dashboard
│   ├── ball_review/            # 10-model ball evaluation outputs
│   ├── ball_trail/             # Highlights.mp4, tracks.js & interactive viewer
│   ├── bench5/                 # GSR validation reports & heatmap comparisons
│   ├── boxer20/                # Boxer + V8 KI ball fusion benchmark
│   ├── possession_v3/          # Possession V3 scores & interactive clips
│   ├── realtime_bench/         # FPS / latency / lookahead benchmark results
│   └── tactics4/               # Visible-only minimap & shape exports
├── scripts/
│   └── build_tensorrt_engines.py  # Build FP16 TensorRT engines locally
├── src/cvfootball/             # Core Python package (pipeline, ReID, ball, control)
├── tests/                      # Unit tests for pipeline policies & foundations
├── index.html                  # GitHub Pages redirect to outputs/ui_preview/
└── requirements.txt            # Core Python dependencies
```

---

## Quick Start

### 1. Browse the Offline 7-Clip Dashboard
Open [**tin60giay.github.io/cv-football-analytics**](https://tin60giay.github.io/cv-football-analytics/) or serve the repo locally over HTTP and visit `/outputs/ui_preview/index.html`.

### 2. Run the Live YouTube / MP4 GPU Studio (NVIDIA GPU)
```powershell
# Install core dependencies
pip install -r requirements.txt

# Download weights from Release v1.0.0 into assets/models/:
#   detector_best34.pt, V8_game8_20e.pt, osnet_sportsmot_state.pt
# Optional: build TensorRT FP16 engines on your local GPU
pip install "tensorrt-cu12<11" onnx onnxslim onnxruntime-gpu
python scripts/build_tensorrt_engines.py

# Launch unified server (Tab 1: Offline 7-Clip + Tab 2: Live YouTube/MP4 GPU)
experiments\youtube_live\run_youtube_live.bat
# Open http://127.0.0.1:8765
```

### 3. Run Unit Tests
```powershell
pytest tests/
```

---

## Methodology & Scope Notes

- **Visible-only tactical geometry:** Single-view broadcast cameras only capture a subset of the pitch. Team width, depth, convex hull area, defensive lines, and FoV-clipped Voronoi overlays reflect *observed* outfield players (4–10 per side) and should not be extrapolated to full 11v11 formations or match-wide possession percentages.
- **Offline vs. causal latency:** `V8 YOLO26m + C+V` uses full-clip offline lookahead (GTA-Link + track-level Team Voting). Real-time streaming operates causally (`0 s` lookahead) with a brief EMA convergence window after occlusions.
- **Independent checks:** Exploratory heuristic ID-repair rounds (`round8`–`round12`) were evaluated across external SportsMOT/TeamTrack segments without altering the locked `V8 + C+V` default (see [`outputs/round12/report.md`](outputs/round12/report.md)).
- **Possession V3 checkpoints:** Evaluated on AI-reviewed proxy labels rather than independent human annotations.

## Credits & References

Built with Ultralytics YOLO (`YOLO11` / `YOLO26`), BoT-SORT, Sports OSNet x1.0 (`SportsMOT`), `GTA-Link`, `No Bells, Just Whistles` (`NBJW`), `SoccerNet-Tracking` / `GSR 2024`, `TensorRT 10.16`, `FastAPI`, `FFmpeg`, and `yt-dlp`.
