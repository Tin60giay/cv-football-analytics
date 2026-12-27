# SoccerNet fine-tune: YOLO26s / YOLO26m

Deliverables:

- `project_GPT/notebooks/14_soccernet_finetune_yolo26s_m_20epochs.ipynb`
- `v10_eval_62_images.zip` (14.27 MB), only the exact 43 validation + 19 test images and labels from Roboflow v10. Every file hash matches the previous export; no credentials or training images included.

Keep CVFB SoccerNet Tracking and the two existing Kaggle model versions attached. Add the small V10 ZIP as Input, enable T4 x2 and Internet, import the notebook and Run All. The model paths provided by the user are already configured.

The standalone notebook embeds all code, canonical remapped SoccerNet labels, byte hashes, split specification, fixed feature-model revision and verified before-training metrics. It does not need Roboflow/API keys, does not download SoccerNet, and reuses the previous Python 3.11 environment if available.

Training starts a NEW fine-tune from each V10 `best.pt`, with a NEW optimizer: 20 epochs, image1280, batch6/model, AdamW LR0.0005, seed42, warmup1, mosaic0.5, close_mosaic5, weight decay0.0005. Independent one-GPU workers are mapped to physical GPUs0/1 before Torch import. Best selection is standard Ultralytics validation fitness (four-class mAP50-95), not regression/test performance.

Data: 5025 train frames from games4/6/7/11, 1000 validation frames/game9, 570 regression frames/game8. Game sets are disjoint. Game8 is a previously used regression set, not an untouched final test. Source-match independence from V10 has not been established. Labels map old SoccerNet0/1/2/3 to canonical2/1/3/0, preserving coordinates. Exact raw frames are found in attached archives or extracted SNMOT directories and verified before training.

After training, GPU0 evaluates models sequentially on SoccerNet and the exact V10 heldout sets, using NMS/FP32/batch1/image1280. Reports compare with verified prior scores tied to the initial checkpoint hashes. Video benchmark/rendering uses FP16. Six30-second H264 clips include ByteTrack foot ellipses, head IDs, cached SigLIP/UMAP/KMeans team colors, yellow ball detections and CSV outputs. Supplemental motmetrics IDF1/switches and ball diagnostics use known game8 clips; not official HOTA/leaderboard results.

`resume_checkpoint.pt` preserves optimizer, EMA and epoch every epoch before final stripping; snapshots are kept every5 epochs in Output. Interrupted work can resume within its original20-epoch plan. To restore a previously downloaded result ZIP into a fresh session, attach it and set `RESUME_RESULTS` to its path while keeping the same RUN_NAME/config/initial inputs. This does not automatically extend a completed20-epoch run to50.

Final ZIP includes best/last/latest full resume checkpoints, reports, before/after plots, training/evaluation curves, per-model status, source, hashes, logs, detections and videos. Dataset, environment, feature-model cache and duplicate periodic snapshots are excluded. Stage failures remain explicit; export can package partial results after workers have stopped. Browser auto-download is best effort with FileLink fallback.

Local QA is short integration testing, not full20-epoch training or a claim of measured two-T4 behavior. See `qa_run/verification.json` and `qa.log`. The notebook itself requires two GPUs at preflight; the local QA runs real S/M checkpoints sequentially on one GPU.
