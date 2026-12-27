# SoccerNet checkpoint evaluation

Deliverable: `project_GPT/notebooks/13_soccernet_checkpoint_evaluation_kaggle.ipynb`.

Import into the Kaggle notebook with **CVFB SoccerNet Tracking**, **YOLO26s FuutBull** and **YOLO26m FuutBull** attached. Enable GPU and Internet, then Run All. The supplied model-version paths are already configured. Only `best.pt` is used. No training calls or optimizer updates exist in the runner.

The notebook embeds its complete runner, renderer, remapped labels and source-image hashes. It retrieves exact images from attached SoccerNet `train.zip`/`test.zip`, extracted `SNMOT-*/img1` directories, or existing prepared flat image names. It never downloads SoccerNet. Model hashes must match the completed reproduction ZIP.

- Default active models: YOLO26s and YOLO26m. If the old YOLOv8x `best.pt` or its results ZIP is also attached, it is automatically recognized by SHA256 and included.
- Validation: game 9, 1,000 sampled frames. Regression: game 8, 570 sampled frames, previously used; not an untouched final test. Independence of source matches from Roboflow v10 remains unverified.
- SoccerNet class IDs are remapped **0→2, 1→1, 2→3, 3→0**, preserving all coordinates. Canonical order: ball, goalkeeper, player, referee.
- Accuracy: same pinned Ultralytics runtime, NMS head, FP32, image 1280, batch 1, confidence 0.001, NMS IoU 0.7, max 300 detections. Ultralytics AP and per-class P/R, PR/F1 curves, confusion matrices and predicted YOLO text labels are saved. No optional COCO evaluator is auto-installed.
- Detector benchmark: serial GPU 0, FP16 batch 1, 10 warmup + 120 measured frames. Predict includes preprocessing, postprocessing and output transfer; excludes decoding and the rest of the video pipeline.
- Videos: SNMOT-136, SNMOT-139, SNMOT-145, 30 seconds each per model. ByteTrack + SigLIP/UMAP/KMeans team colors, foot ellipses, overhead track IDs, yellow detected balls. Feature model revision pinned; original Roboflow sports MIT license included. Ground-truth MOT annotations are available but IDF1/HOTA are not computed.
- Final ZIP includes weights, metrics, plots, videos, CSV, source, hashes and logs. Datasets and Python environment excluded. Browser auto-download is best effort with FileLink fallback. Stage failures are explicit in `status.json`; successful stages are preserved and packaged.

Local validation uses the real input archives and real trained checkpoints. Small-image-subset/short-video smoke outputs under `qa_run` are integration checks, **not accuracy results** and **not Kaggle/T4 speed measurements**. See `qa_run/verification.json` for completed scope.

`build_notebook.py` builds the standalone file. `asset_index.json` is built from the existing local SoccerNet cache and demo bundle, and contains labels plus byte hashes, not image pixels. Delete that generated index only when deliberately rebuilding its source dataset specification.
