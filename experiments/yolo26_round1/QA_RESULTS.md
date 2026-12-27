# Local preparation checks — 2026-10-15

- Notebook schema, all executable Python cells, nested preflight and embedded runner: valid.
- Coordinator test with real child processes: physical GPU masks `0` / `1` are distinct; a failing first worker does not kill the other; partial export path remains available.
- Local CUDA integration: both YOLO26s and YOLO26m completed a one-epoch smoke on 4 train / 2 val / 2 test images with deliberately synthetic labels. Both heads evaluated; serial batch-1 benchmark, H.264 video/CSV generation and a CRC-verified ZIP completed. These scores are not meaningful model-quality results.
- Additional YOLO26m 1280-pixel training smoke completed on the local RTX 4060 Laptop GPU. This does not certify memory or speed on Kaggle T4.
- Pinned SigLIP model/processor downloaded and loaded. Original SigLIP → UMAP → KMeans fit/predict and empty-crop handling passed integration checks.
- Annotation style inspected visually on a source-video frame with the old official checkpoint, explicitly marked as a rendering-only test. Foot ellipses, small head IDs and a yellow ball marker render correctly. This is not a new-model result.
- Standalone pipeline diagram inspected; archive whitelist excludes raw data, caches, private notebook and key; partial archives preserve available checkpoints and logs.
- Linux/Python 3.11 dependency resolution succeeded for the pinned requirements.
- Credential isolation verified without printing the value: configured only in the private notebook, absent from runner/config/report inputs.

The actual 2×T4, 50-epoch experiment has **not** been run by this preparation. The notebook performs its own two-GPU preflight, verifies v10 against the previous ZIP's image/label fingerprint, and records actual runtime/progress/results.

## Preparation import fix

The returned Kaggle notebook stopped before training: `WEIGHTS_DIR` was imported from `ultralytics.utils.checks`, where it is not a module-level export. The earlier smoke covered train/eval/render but did not execute this preparation block. The fix reads `ultralytics.settings['weights_dir']` through the public API. A regression test now loads the official PyPI 8.4.174 wheel and exercises relative/absolute AMP cache paths, reuse, and refusal to overwrite a different existing checkpoint.
