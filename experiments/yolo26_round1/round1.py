"""Kaggle round 1: independent YOLO26s/m workers, evaluation, clean videos, export.

Never import torch in the notebook coordinator. CUDA_VISIBLE_DEVICES is set before
this worker imports CUDA; both workers therefore use logical device=0.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import hashlib
import html
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

NAMES = ["ball", "goalkeeper", "player", "referee"]
COUNTS = {"train": 250, "valid": 43, "test": 19}
COMMIT = "42c80c06b6b65a7f89455b89fe31cdf4c38ba227"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MODEL_NAMES = ("yolo26s", "yolo26m")
VIDEO_IDS = {
    "2e57b9_0.mp4": "19PGw55V8aA6GZu5-Aac5_9mCy3fNxmEf",
    "0bfacc_0.mp4": "12TqauVZ9tLAv8kWxTTBFWtgt2hNQ4_ZF",
    "08fd33_0.mp4": "1OG8K6wqUw9t7lp9ms1M48DxRhwTYciK-",
}


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "tolist"):
        return clean_json(value.tolist())
    if hasattr(value, "item"):
        return clean_json(value.item())
    return value


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(clean_json(data), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_names(names):
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda k: int(k))]
    if list(names) != NAMES:
        raise ValueError(f"Class order must be {NAMES}; received {names}")


def dataset_fingerprint(records):
    fields = ["split", "name", "image_sha256", "label_sha256"]
    canonical = [{k: record[k] for k in fields} for record in sorted(records, key=lambda r: (r["split"], r["name"]))]
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def prepare_amp_cache(assets):
    """Use the public settings API, not an internal checks-module import."""
    from ultralytics import settings
    amp_cache = Path(settings["weights_dir"])
    if not amp_cache.is_absolute():
        amp_cache = assets / amp_cache
    amp_cache.mkdir(parents=True, exist_ok=True)
    source = assets / "yolo26n.pt"
    target = amp_cache / "yolo26n.pt"
    if target.resolve() != source.resolve():
        if target.exists() and sha(target) != sha(source):
            raise RuntimeError("Existing AMP-check cache differs; it was not overwritten. Use an isolated clean YOLO_CONFIG_DIR.")
        if not target.exists():
            shutil.copy2(source, target)
    return target


def prepare(root, cfg):
    import yaml
    import cv2
    from ultralytics import YOLO

    root.mkdir(parents=True, exist_ok=True)
    explicit = cfg.get("data_input")
    candidates = [Path(explicit)] if explicit else []
    candidates += [Path("/kaggle/working/roboflow_soccer_reference/dataset_v10"), root / "dataset_v10"]
    target = next((p for p in candidates if (p / "data.yaml").is_file()), None)
    if explicit and target != Path(explicit):
        raise FileNotFoundError("DATA_INPUT must point to the exported v10 folder containing data.yaml")
    if target is None:
        target = root / "dataset_v10"
        key = os.environ.get("ROBOFLOW_API_KEY", "")
        if not key:
            raise RuntimeError("Dataset v10 missing. Set ROBOFLOW_API_KEY in the configuration cell or DATA_INPUT.")
        from roboflow import Roboflow
        try:
            # SDK errors may include a signed URL. Do not leak it to saved logs.
            with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                Roboflow(api_key=key).workspace("roboflow-jvuqo").project(
                    "football-players-detection-3zvbc").version(10).download("yolov8", location=str(target))
        except Exception:
            raise RuntimeError("Roboflow v10 download failed. Check login/key or use DATA_INPUT.") from None
    target = target.resolve()
    check_names(yaml.safe_load((target / "data.yaml").read_text(encoding="utf-8"))["names"])
    records, instances, hashes, groups = [], {}, {}, {}
    for split, expected in COUNTS.items():
        images = sorted(p for p in (target / split / "images").iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if len(images) != expected:
            raise ValueError(f"Wrong v10 {split} count: {len(images)} != {expected}")
        instances[split] = [0] * 4
        groups[split] = []
        for image in images:
            label = target / split / "labels" / (image.stem + ".txt")
            if not label.is_file():
                raise FileNotFoundError(f"Missing label: {label}")
            for line in label.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = [float(x) for x in line.split()]
                if (len(row) != 5 or row[0] != int(row[0]) or int(row[0]) not in range(4)
                        or not all(math.isfinite(x) and 0 <= x <= 1 for x in row[1:])
                        or row[3] <= 0 or row[4] <= 0):
                    raise ValueError(f"Invalid label: {label}")
                instances[split][int(row[0])] += 1
            image_hash = sha(image)
            hashes.setdefault(image_hash, []).append(f"{split}/{image.name}")
            group = "_".join(image.stem.split("_")[:2])
            groups[split].append(group)
            records.append({"split": split, "name": image.name, "image_sha256": image_hash,
                            "label_sha256": sha(label), "filename_group": group})
    if instances["valid"] != [39, 32, 853, 101]:
        raise ValueError("Validation label counts do not match reference v10")
    duplicates = [v for v in hashes.values() if len({x.split('/')[0] for x in v}) > 1]
    fingerprint = dataset_fingerprint(records)
    expected_fingerprint = read(root / "baseline_yolov8x.json").get("dataset_fingerprint")
    if expected_fingerprint and fingerprint != expected_fingerprint:
        raise ValueError("Dataset image/label hashes differ from the previous YOLOv8x evidence ZIP. Stop and inspect instead of comparing different exports.")
    manifest = {"dataset": "roboflow-jvuqo/football-players-detection-3zvbc/10", "counts": COUNTS,
                "dataset_fingerprint": fingerprint, "matches_previous_yolov8x_export": fingerprint == expected_fingerprint if expected_fingerprint else None,
                "instances": dict((s, dict(zip(NAMES, v))) for s, v in instances.items()), "files": records,
                "cross_split_exact_duplicates": duplicates,
                "filename_group_overlap_with_train": {
                    s: {"images": len(v), "overlapping_images": sum(g in set(groups['train']) for g in v)}
                    for s, v in groups.items() if s != "train"},
                "limitation": "Original v10 split is preserved. Filename groups suggest source overlap; this is not an unseen-match test."}
    save(root / "evidence/dataset_manifest.json", manifest)
    data = {"path": str(target), "train": "train/images", "val": "valid/images", "test": "test/images", "names": NAMES, "nc": 4}
    (root / "data_resolved.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    assets = root / "assets"
    assets.mkdir(exist_ok=True)
    previous_cwd = Path.cwd()
    try:
        os.chdir(assets)
        # Serial download, including the AMP-check model, prevents worker races.
        for model_name in ["yolo26n", *MODEL_NAMES]:
            print(f"[prepare] pretrained {model_name}", flush=True)
            YOLO(f"{model_name}.pt")
    finally:
        os.chdir(previous_cwd)
    prepare_amp_cache(assets)
    asset_records = [{"name": f"{n}.pt", "sha256": sha(assets / f"{n}.pt")} for n in MODEL_NAMES]
    import gdown
    for filename in cfg["videos"]:
        destination = assets / filename
        old = Path("/kaggle/working/roboflow_soccer_reference/upstream/examples/soccer/data") / filename
        if not destination.exists() and old.is_file():
            shutil.copy2(old, destination)
        if not destination.exists():
            if not gdown.download(id=VIDEO_IDS[filename], output=str(destination), quiet=False):
                raise RuntimeError(f"Video download failed: {filename}")
        cap = cv2.VideoCapture(str(destination))
        good, frame = cap.read()
        frame_count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if not good or frame is None or frame_count <= 0 or fps <= 0:
            raise ValueError(f"Invalid source video: {destination}")
        asset_records.append({"name": filename, "sha256": sha(destination), "frames": frame_count, "fps": fps,
                              "source": f"https://drive.google.com/uc?id={VIDEO_IDS[filename]}"})
    # Read-only copy of the original team-classifier code, pinned to our audit.
    upstream = assets / "sports"
    if not upstream.exists():
        subprocess.run(["git", "clone", "--no-checkout", "--depth", "1", "https://github.com/roboflow/sports.git", str(upstream)], check=True)
        subprocess.run(["git", "-C", str(upstream), "fetch", "--depth", "1", "origin", COMMIT], check=True)
        subprocess.run(["git", "-C", str(upstream), "checkout", "--detach", COMMIT], check=True)
    head = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(["git", "-C", str(upstream), "diff", "--name-only", "HEAD"], text=True).strip()
    if head != COMMIT or changes:
        raise ValueError("The pinned team-classifier source was changed")
    print("[prepare] verify/download SigLIP team-classifier weights before training", flush=True)
    from transformers import AutoProcessor, SiglipVisionModel
    processor = AutoProcessor.from_pretrained("google/siglip-base-patch16-224")
    features_model = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224")
    del processor, features_model
    gc.collect()
    save(root / "evidence/assets.json", {"sports_commit": COMMIT, "assets": asset_records})
    (root / "evidence/pip_freeze.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    print("[prepare] v10 verified; pretrained models and three source videos ready.", flush=True)


def gpu_info():
    import torch
    return {"visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "cuda_available": torch.cuda.is_available(),
            "torch": torch.__version__, "ultralytics": importlib.metadata.version("ultralytics"),
            "python": sys.version, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_vram_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None}


def train(root, cfg, name):
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required; no silent CPU fallback")
    # AMP verification may load yolo26n.pt by basename: use the serially prefetched cache.
    os.chdir(root / "assets")
    out = root / "models" / name
    out.mkdir(parents=True, exist_ok=True)
    status_file = out / "train_status.json"
    if status_file.is_file() and read(status_file).get("state") == "complete":
        status = read(status_file)
        if sha(out / "train/weights/best.pt") != status["best_sha256"]:
            raise ValueError("Existing best.pt hash differs from completed run")
        print(f"[{name}] training already complete; skip (same saved config).", flush=True)
        return
    run = out / "train"
    resume = False
    source = root / "assets" / f"{name}.pt"
    if run.exists() and any(run.iterdir()):
        if not cfg.get("resume_interrupted", True):
            raise RuntimeError("Partial run exists. Enable RESUME_INTERRUPTED or choose a new RUN_NAME.")
        source = run / "weights/last.pt"
        if not source.is_file():
            raise RuntimeError("Partial run has no last.pt; choose a new RUN_NAME instead of overwriting.")
        checkpoint = torch.load(source, map_location="cpu", weights_only=False)
        if checkpoint.get("optimizer") is None or checkpoint.get("epoch", -1) < 0:
            raise RuntimeError("Checkpoint cannot resume training. Inspect logs and use a new RUN_NAME.")
        del checkpoint
        resume = True
    started = time.time()
    save(status_file, {"state": "running", "started": started, "resume": resume, "runtime": gpu_info()})
    model = YOLO(str(source))

    def epoch_start(trainer):
        save(out / "progress.json", {"stage": "train", "epoch_started": trainer.epoch + 1,
                                    "total_epochs": trainer.epochs, "elapsed_seconds": time.time() - started})

    def epoch_end(trainer):
        if trainer.epoch >= trainer.epochs:
            return  # final best.pt validation reuses this hook after the epoch loop
        elapsed = time.time() - started
        completed = trainer.epoch + 1
        save(out / "progress.json", {"stage": "train", "epoch_completed": completed,
                                    "total_epochs": trainer.epochs, "elapsed_seconds": elapsed,
                                    "metrics": trainer.metrics,
                                    "eta_seconds_rough": elapsed / max(1, completed - trainer.start_epoch) * (trainer.epochs - completed)})
        print(f"[{name}] epoch {completed}/{trainer.epochs}; elapsed {elapsed / 60:.1f} min", flush=True)

    model.add_callback("on_train_epoch_start", epoch_start)
    model.add_callback("on_fit_epoch_end", epoch_end)
    args = dict(data=str(root / "data_resolved.yaml"), epochs=cfg["epochs"], imgsz=cfg["imgsz"],
                batch=cfg["batch"], device=0, workers=cfg["workers"], seed=cfg["seed"], deterministic=True,
                optimizer="AdamW", lr0=0.00125, momentum=0.9, weight_decay=0.0005, nbs=64,
                amp=True, cache=False, patience=cfg["epochs"], close_mosaic=10,
                project=str(out), name="train", exist_ok=True, plots=True, save=True, save_period=10,
                verbose=False)
    save(out / "train_protocol.json", {"runtime": gpu_info(), "pretrained_sha256": sha(root / "assets" / f"{name}.pt"),
                                       "args": args, "resume": resume, "note": "Independent single-GPU run; batch is per model, not DDP."})
    if resume:
        model.train(resume=True, device=0, workers=cfg["workers"])
    else:
        model.train(**args)
    best = run / "weights/best.pt"
    if not best.is_file() or not (run / "weights/last.pt").is_file():
        raise RuntimeError("Training returned without both best.pt and last.pt")
    checkpoints = []
    for path in [best, run / "weights/last.pt"]:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        history = checkpoint.get("train_results", {}).get("epoch", [])
        checkpoints.append({"name": path.name, "sha256": sha(path), "bytes": path.stat().st_size,
                            "version": checkpoint.get("version"), "date": checkpoint.get("date"),
                            "stored_epoch": checkpoint.get("epoch"),
                            "last_epoch_in_saved_history": history[-1] if history else None,
                            "can_resume_with_optimizer": checkpoint.get("optimizer") is not None and checkpoint.get("epoch", -1) >= 0,
                            "train_args": checkpoint.get("train_args"), "train_metrics": checkpoint.get("train_metrics")})
        del checkpoint
    save(out / "checkpoints.json", checkpoints)
    save(status_file, {"state": "complete", "seconds_this_invocation": time.time() - started,
                       "resume": resume, "best_sha256": sha(best), "last_sha256": sha(run / "weights/last.pt"),
                       "runtime": gpu_info()})
    save(out / "progress.json", {"stage": "training complete", "epoch_completed": cfg["epochs"]})


def evaluate(root, cfg, name):
    import numpy as np
    import torch
    from ultralytics import YOLO
    out = root / "models" / name
    best = out / "train/weights/best.pt"
    if not (out / "train_status.json").is_file() or read(out / "train_status.json")["state"] != "complete":
        raise RuntimeError(f"{name} training is incomplete")
    digest = sha(best)
    records = []
    heads = ["nms", "e2e"] if cfg["evaluate_both_heads"] else [cfg["video_head"]]
    for head in heads:
        for split in ["val", "test"]:
            print(f"[{name}] eval {split}/{head}", flush=True)
            model = YOLO(str(best))
            check_names(model.names)
            started = time.time()
            kwargs = {"nms": False} if head == "e2e" else {}
            metrics = model.val(data=str(root / "data_resolved.yaml"), split=split, imgsz=cfg["imgsz"],
                                batch=1, device=0, workers=cfg["workers"], quantize=32, plots=True,
                                project=str(out / "eval"), name=f"{split}_{head}", exist_ok=True,
                                verbose=False, **kwargs)
            classes = {}
            for i, class_id in enumerate(metrics.box.ap_class_index):
                classes[NAMES[int(class_id)]] = {
                    "precision": float(metrics.box.p[i]), "recall": float(metrics.box.r[i]),
                    "ap50": float(metrics.box.ap50[i]), "ap50_95": float(metrics.box.ap[i])}
            record = {"model": name, "split": split, "head": head, "imgsz": cfg["imgsz"], "batch": 1,
                      "half": False, "best_sha256": digest, "all": {
                          "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
                          "ap50": float(metrics.box.map50), "ap50_95": float(metrics.box.map)},
                      "classes": classes, "ultralytics_speed_ms": metrics.speed,
                      "seconds": time.time() - started, "runtime": gpu_info(),
                      "confusion_matrix": np.asarray(metrics.confusion_matrix.matrix).tolist(),
                      "note": "P/R are the evaluator-selected operating point, not video-threshold error rates."}
            save(out / "eval" / f"{split}_{head}.json", record)
            records.append(record)
            del model, metrics
            gc.collect()
            torch.cuda.empty_cache()
    save(out / "evaluation.json", records)


def benchmark(root, cfg, name):
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    out = root / "models" / name
    best = out / "train/weights/best.pt"
    model = YOLO(str(best))
    source = root / "assets" / cfg["videos"][0]
    results = []
    for head in ["nms", "e2e"]:
        kwargs = {"nms": False} if head == "e2e" else {}
        cap = cv2.VideoCapture(str(source))
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Benchmark video is unreadable")
        args = dict(imgsz=cfg["imgsz"], conf=min(cfg["person_conf"], cfg["ball_conf"]), iou=0.7,
                    device=0, quantize=16 if cfg["inference_half"] else 32, verbose=False, **kwargs)
        for _ in range(cfg["warmup_frames"]):
            model.predict(frame, **args)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        latencies, decode_ms = [], []
        for _ in range(cfg["benchmark_frames"]):
            before_read = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            decode_ms.append((time.perf_counter() - before_read) * 1000)
            torch.cuda.synchronize()
            started = time.perf_counter()
            prediction = model.predict(frame, **args)[0]
            # Include transfer of the small output needed by ByteTrack.
            prediction.boxes.cpu()
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - started) * 1000)
        cap.release()
        if len(latencies) < 10:
            raise RuntimeError("Too few benchmark frames")
        results.append({"head": head, "frames": len(latencies), "imgsz": cfg["imgsz"], "batch": 1,
                        "half": cfg["inference_half"], "latency_mean_ms": float(np.mean(latencies)),
                        "latency_p50_ms": float(np.percentile(latencies, 50)), "latency_p95_ms": float(np.percentile(latencies, 95)),
                        "detector_fps": 1000 / float(np.mean(latencies)), "mean_decode_ms": float(np.mean(decode_ms)),
                        "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(), "runtime": gpu_info(),
                        "latencies_ms": latencies, "best_sha256": sha(best), "source_sha256": sha(source),
                        "scope": "Sequential one-GPU PyTorch batch-1 predict incl preprocessing/postprocessing/output transfer. Excludes video decode, tracking, team classification, rendering and encoding. Not TensorRT."})
        print(f"[{name}] {head} detector {results[-1]['detector_fps']:.1f} FPS; p95 {results[-1]['latency_p95_ms']:.1f} ms", flush=True)
    save(out / "benchmark.json", results)


def player_crops(frame, detections):
    """Return only nonempty crops; preserve index mapping for safe team updates."""
    h, w = frame.shape[:2]
    crops, indices = [], []
    for i, box in enumerate(detections.xyxy):
        x1, y1, x2, y2 = map(int, box)
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 > x1 and y2 > y1:
            crops.append(frame[y1:y2, x1:x2].copy())
            indices.append(i)
    return crops, indices


def fit_teams(root, cfg, model, source, predictor_args):
    import cv2
    import numpy as np
    import umap
    from sklearn.cluster import KMeans
    sys.path.insert(0, str(root / "assets/sports"))
    from sports.common.team import TeamClassifier

    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    max_frame = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), int(fps * cfg["calibration_seconds"]))
    crops = []
    for index in np.linspace(0, max(0, max_frame - 1), cfg["calibration_sample_frames"], dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if not ok:
            continue
        import supervision as sv
        detections = sv.Detections.from_ultralytics(model.predict(frame, **predictor_args)[0])
        detections = detections[(detections.class_id == 2) & (detections.confidence >= cfg["person_conf"])]
        batch, _ = player_crops(frame, detections)
        crops += batch
        if len(crops) >= cfg["calibration_max_crops"]:
            crops = crops[:cfg["calibration_max_crops"]]
            break
    cap.release()
    if len(crops) < 8:
        return None, {"status": "unavailable", "reason": "fewer than 8 valid calibration crops", "crops": len(crops)}
    classifier = TeamClassifier(device="cuda", batch_size=16)
    classifier.reducer = umap.UMAP(n_components=3, n_neighbors=min(15, len(crops) - 1),
                                   random_state=cfg["seed"], transform_seed=cfg["seed"], n_jobs=1)
    classifier.cluster_model = KMeans(n_clusters=2, random_state=cfg["seed"], n_init=10)
    classifier.fit(crops)
    return classifier, {"status": "ready", "crops": len(crops), "source_seconds_sampled": cfg["calibration_seconds"],
                        "method": "Original SigLIP -> UMAP(3) -> KMeans(2), seeded. Short per-clip calibration; per-track team cache, not the original per-frame classifier."}


def render_annotation(frame, humans, team_ids, balls):
    import cv2
    import numpy as np
    import supervision as sv
    # BGR colors: pink/blue teams, orange referee, gray unknown.
    palette = [(204, 80, 255), (255, 210, 40), (30, 150, 255), (200, 200, 200)]
    colors = np.asarray(team_ids, dtype=int)
    if len(humans):
        annotator = sv.EllipseAnnotator(color=sv.ColorPalette.from_hex(["#FF50CC", "#28D2FF", "#FF961E", "#C8C8C8"]), thickness=2)
        frame = annotator.annotate(frame, humans, custom_color_lookup=colors)
        scale = max(0.45, min(0.7, frame.shape[0] / 1600))
        for box, tracker_id, color_id in zip(humans.xyxy, humans.tracker_id, colors):
            label = str(int(tracker_id))
            (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            x = int(np.clip((box[0] + box[2]) / 2 - width / 2, 0, max(0, frame.shape[1] - width - 1)))
            y = int(np.clip(box[1] - 7, height + 2, frame.shape[0] - 2))
            cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (12, 12, 12), 3, cv2.LINE_AA)
            cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, palette[color_id], 1, cv2.LINE_AA)
    for box in balls.xyxy:
        x = int((box[0] + box[2]) / 2)
        y = int((box[1] + box[3]) / 2)
        radius = max(6, int(max(box[2] - box[0], box[3] - box[1]) / 2) + 3)
        cv2.circle(frame, (x, y), radius, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.circle(frame, (x, y), radius, (0, 255, 255), 2, cv2.LINE_AA)
        tip = y - radius - 4
        triangle = np.array([[x, tip], [x - 6, tip - 10], [x + 6, tip - 10]], dtype=np.int32)
        cv2.fillConvexPoly(frame, triangle, (0, 255, 255), cv2.LINE_AA)
    return frame


def video(root, cfg, name):
    import cv2
    import numpy as np
    import torch
    import supervision as sv
    from ultralytics import YOLO
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required to produce browser-compatible H.264 videos")
    out = root / "models" / name
    destination = out / "videos"
    destination.mkdir(exist_ok=True)
    best = out / "train/weights/best.pt"
    model = YOLO(str(best))
    check_names(model.names)
    extra = {"nms": False} if cfg["video_head"] == "e2e" else {}
    predictor_args = dict(imgsz=cfg["imgsz"], conf=min(cfg["person_conf"], cfg["ball_conf"]),
                          iou=0.7, device=0, quantize=16 if cfg["inference_half"] else 32, verbose=False, **extra)
    records = []
    for filename in cfg["videos"]:
        source = root / "assets" / filename
        print(f"[{name}] video {filename}: short team calibration", flush=True)
        calibration_start = time.perf_counter()
        teams, calibration = fit_teams(root, cfg, model, source, predictor_args)
        calibration_seconds = time.perf_counter() - calibration_start
        cap = cv2.VideoCapture(str(source))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        target_frames = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), int(round(fps * cfg["video_seconds"])))
        factor = min(1.0, cfg["output_max_width"] / width)
        output_size = (int(width * factor) // 2 * 2, int(height * factor) // 2 * 2)
        temporary = destination / f"{source.stem}_temporary.mp4"
        final = destination / f"{source.stem}_{name}_ellipse_ball.mp4"
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, output_size)
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("OpenCV video writer could not open")
        tracker = sv.ByteTrack(track_activation_threshold=0.25, lost_track_buffer=30,
                               minimum_matching_threshold=0.8, frame_rate=int(round(fps)), minimum_consecutive_frames=3)
        cache, track_rows, latencies = {}, [], []
        frame_count, frames_with_ball = 0, 0
        clip_started = time.perf_counter()
        midpoint = max(1, target_frames // 2)
        try:
            for frame_index in range(target_frames):
                ok, frame = cap.read()
                if not ok:
                    break
                torch.cuda.synchronize()
                started = time.perf_counter()
                raw = sv.Detections.from_ultralytics(model.predict(frame, **predictor_args)[0])
                balls = raw[(raw.class_id == 0) & (raw.confidence >= cfg["ball_conf"])]
                people = raw[(raw.class_id != 0) & (raw.confidence >= cfg["person_conf"])]
                humans = tracker.update_with_detections(people)
                team_ids = np.full(len(humans), 3, dtype=int)
                # Referees have a distinct color; tracker IDs remain the original ByteTrack IDs.
                team_ids[humans.class_id == 3] = 2
                players = humans[humans.class_id == 2]
                candidates = [i for i, tid in enumerate(players.tracker_id)
                              if int(tid) not in cache or frame_index - cache[int(tid)][1] >= cfg["team_refresh_frames"]]
                if teams is not None and candidates:
                    selected = players[np.asarray(candidates, dtype=int)]
                    crops, valid_indices = player_crops(frame, selected)
                    if crops:
                        labels = teams.predict(crops)
                        for j, label in zip(valid_indices, labels):
                            tid = int(selected.tracker_id[j])
                            votes = cache.get(tid, (None, 0, [0, 0]))[2].copy()
                            votes[int(label)] += 1
                            cache[tid] = (int(np.argmax(votes)), frame_index, votes)
                for i, (class_id, tid) in enumerate(zip(humans.class_id, humans.tracker_id)):
                    if int(class_id) == 2 and int(tid) in cache:
                        team_ids[i] = cache[int(tid)][0]
                # Never take the mean of an empty team (the old NaN warning).
                centers = (humans.xyxy[:, :2] + humans.xyxy[:, 2:]) / 2 if len(humans) else np.empty((0, 2))
                team_centers = {}
                for team_id in [0, 1]:
                    mask = (humans.class_id == 2) & (team_ids == team_id)
                    if np.any(mask):
                        team_centers[team_id] = np.mean(centers[mask], axis=0)
                if len(team_centers) == 2:
                    for i in np.flatnonzero(humans.class_id == 1):
                        team_ids[i] = min(team_centers, key=lambda t: float(np.linalg.norm(centers[i] - team_centers[t])))
                annotated = render_annotation(frame.copy(), humans, team_ids, balls)
                torch.cuda.synchronize()
                latencies.append((time.perf_counter() - started) * 1000)
                if frame_index in {0, midpoint}:
                    cv2.imwrite(str(destination / f"{source.stem}_frame{frame_index:04d}.jpg"), annotated)
                if annotated.shape[1::-1] != output_size:
                    annotated = cv2.resize(annotated, output_size, interpolation=cv2.INTER_AREA)
                writer.write(annotated)
                for group, detections in [("human", humans), ("ball", balls)]:
                    for i, (box, class_id, confidence) in enumerate(zip(detections.xyxy, detections.class_id, detections.confidence)):
                        track_rows.append({"frame": frame_index, "time_seconds": frame_index / fps,
                                           "class_name": NAMES[int(class_id)], "tracker_id": int(detections.tracker_id[i]) if group == "human" else "",
                                           "team": int(team_ids[i]) if group == "human" else "", "confidence": float(confidence),
                                           "x1": float(box[0]), "y1": float(box[1]), "x2": float(box[2]), "y2": float(box[3])})
                frame_count += 1
                frames_with_ball += bool(len(balls))
                if (frame_index + 1) % 50 == 0:
                    elapsed = time.perf_counter() - clip_started
                    print(f"[{name}] {filename}: {frame_index + 1}/{target_frames} frames; {elapsed:.0f}s", flush=True)
                # Bounded cache when the user increases clip length.
                if frame_index % 100 == 0:
                    cache = {tid: value for tid, value in cache.items() if frame_index - value[1] <= 250}
        finally:
            cap.release()
            writer.release()
        pipeline_wall = time.perf_counter() - clip_started
        if frame_count != target_frames:
            raise RuntimeError(f"Video ended early: {frame_count}/{target_frames} frames")
        encode_started = time.perf_counter()
        subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(temporary),
                        "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final)], check=True)
        encode_seconds = time.perf_counter() - encode_started
        check = cv2.VideoCapture(str(final))
        readable, _ = check.read()
        saved_frames = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
        check.release()
        if not readable or abs(saved_frames - frame_count) > 1:
            raise RuntimeError(f"Output video verification failed: {final}")
        temporary.unlink()
        tracking_file = destination / f"{source.stem}_detections.csv"
        fieldnames = ["frame", "time_seconds", "class_name", "tracker_id", "team", "confidence", "x1", "y1", "x2", "y2"]
        with tracking_file.open("w", newline="", encoding="utf-8") as handle:
            writer_csv = csv.DictWriter(handle, fieldnames=fieldnames)
            writer_csv.writeheader()
            writer_csv.writerows(track_rows)
        record = {"model": name, "video": final.name, "source": filename, "source_sha256": sha(source),
                  "best_sha256": sha(best), "output_sha256": sha(final), "head": cfg["video_head"],
                  "frames": frame_count, "source_fps": fps, "output_size": output_size,
                  "calibration": calibration, "calibration_seconds": calibration_seconds,
                  "pipeline_wall_seconds": pipeline_wall, "pipeline_including_decode_render_write_fps": frame_count / pipeline_wall,
                  "processing_p50_ms": float(np.percentile(latencies, 50)), "processing_p95_ms": float(np.percentile(latencies, 95)),
                  "h264_encode_seconds": encode_seconds, "frames_with_ball_detection": frames_with_ball,
                  "person_conf": cfg["person_conf"], "ball_conf": cfg["ball_conf"],
                  "ball_method": "Same newly trained detector, class ball. Yellow circle/triangle; no separate ball model, interpolation, or invented detections.",
                  "tracking": "ByteTrack IDs within each clip, not jersey numbers or cross-camera identity. No tracking ground truth available.",
                  "timing_scope": "GPU-serial render run. Wall FPS includes decode, predict, tracking, cached team inference, draw, resize, mp4v write; excludes upfront calibration and final H.264 transcode.",
                  "runtime": gpu_info()}
        records.append(record)
        save(destination / "video_manifest.json", records)
        print(f"[{name}] saved {final.name}; ball detected in {frames_with_ball}/{frame_count} frames (not recall)", flush=True)
        del teams
        gc.collect()
        torch.cuda.empty_cache()


def csv_write(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def report(root, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    output = root / "report"
    output.mkdir(exist_ok=True)
    baseline = read(root / "baseline_yolov8x.json")
    evaluations, benchmarks, videos, statuses = [], [], [], {}
    for name in MODEL_NAMES:
        folder = root / "models" / name
        for filename, collection in [("evaluation.json", evaluations), ("benchmark.json", benchmarks), ("videos/video_manifest.json", videos)]:
            path = folder / filename
            if path.exists():
                for item in read(path):
                    collection.append({"model": name, **item})
        statuses[name] = read(folder / "train_status.json") if (folder / "train_status.json").exists() else {"state": "not started"}
    rows = []
    for entry in evaluations:
        for class_name, metrics in {"all": entry["all"], **entry["classes"]}.items():
            rows.append({"model": entry["model"], "split": entry["split"], "head": entry["head"], "class": class_name, **metrics,
                         "provenance": "current run", "best_sha256": entry["best_sha256"]})
    for split in ["val", "test"]:
        entry = baseline[split]
        for class_name, metrics in {"all": entry["all"], **entry["classes"]}.items():
            rows.append({"model": "yolov8x_retrained", "split": split, "head": "historical_nms", "class": class_name, **metrics,
                         "provenance": "previous ZIP; rounded CLI metrics, old runtime and batch=16", "best_sha256": baseline["best_sha256"]})
    fields = ["model", "split", "head", "class", "precision", "recall", "ap50", "ap50_95", "provenance", "best_sha256"]
    csv_write(output / "metrics_comparison.csv", rows, fields)
    csv_write(output / "detector_speed.csv", benchmarks, ["model", "head", "frames", "imgsz", "half", "detector_fps", "latency_p50_ms", "latency_p95_ms", "peak_allocated_vram_bytes"])
    csv_write(output / "video_speed.csv", videos, ["model", "source", "frames", "pipeline_including_decode_render_write_fps", "processing_p95_ms", "calibration_seconds", "h264_encode_seconds", "frames_with_ball_detection"])
    save(output / "summary.json", {"training": statuses, "evaluations": evaluations, "detector_benchmarks": benchmarks, "videos": videos,
                                   "baseline": baseline, "tracking_metrics": None, "tracking_metrics_reason": "No ground-truth track IDs; visual review only."})
    plt.rcParams.update({"figure.dpi": 140, "font.size": 10})

    def figure_save(fig, filename):
        fig.savefig(output / f"{filename}.png", bbox_inches="tight")
        fig.savefig(output / f"{filename}.svg", bbox_inches="tight")
        plt.close(fig)

    # A readable diagram of the actual run, including the separate ball branch.
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.axis("off")
    nodes = [(0.08, .58, "Source frame"), (.30, .58, "YOLO26s / YOLO26m\nnew best.pt"),
             (.53, .76, "People -> ByteTrack\nSigLIP + UMAP + KMeans\nteam cache per track"),
             (.53, .25, "Ball detections\nyellow circle + triangle"),
             (.84, .58, "Foot ellipse + head ID\nH.264 test videos\nCSV detections")]
    for x, y, label in nodes:
        ax.text(x, y, label, ha="center", va="center", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=.7", facecolor="#e8f1fa", edgecolor="#3b6791"))
    for x1, y1, x2, y2 in [(.16,.58,.21,.58),(.39,.62,.43,.73),(.39,.5,.43,.29),(.65,.73,.75,.62),(.65,.29,.75,.5)]:
        ax.annotate("", xy=(x2,y2), xytext=(x1,y1), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=1.8))
    ax.set_title("Video pipeline: one model at a time on GPU 0 after both training jobs finish")
    figure_save(fig, "pipeline")

    manifest = read(root / "evidence/dataset_manifest.json")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].bar(list(COUNTS), list(COUNTS.values()), color=["#3982b8", "#e69a40", "#66a86a"])
    axes[0].set_title("Images per original v10 split")
    x = np.arange(4)
    for i, split in enumerate(COUNTS):
        axes[1].bar(x + (i-1)*.25, [manifest['instances'][split][n] for n in NAMES], width=.25, label=split)
    axes[1].set_xticks(x, NAMES, rotation=15)
    axes[1].set_title("Object instances")
    axes[1].legend()
    figure_save(fig, "dataset")

    val_entries = [e for e in evaluations if e["split"] == "val"]
    if val_entries:
        labels, values = ["v8x (historical)"], [[baseline["val"]["classes"][n]["ap50_95"]*100 for n in NAMES]]
        for entry in val_entries:
            labels.append(f"{entry['model']} / {entry['head']}")
            values.append([entry["classes"].get(n, {}).get("ap50_95", 0)*100 for n in NAMES])
        fig, ax = plt.subplots(figsize=(12, 4.5))
        width = .8 / len(labels)
        for i, (label, value) in enumerate(zip(labels, values)):
            ax.bar(np.arange(4) - .4 + width/2 + i*width, value, width, label=label)
        ax.set_xticks(np.arange(4), NAMES)
        ax.set_ylim(0, 100)
        ax.set_ylabel("AP50-95 (%)")
        ax.set_title("v10 validation: historical v8x is a reference, not a matched-runtime rerun")
        ax.legend(fontsize=8, loc="lower right")
        figure_save(fig, "validation_comparison")
    if benchmarks:
        fig, ax = plt.subplots(figsize=(10, 4))
        x = np.arange(len(benchmarks))
        ax.bar(x-.18, [b['latency_p50_ms'] for b in benchmarks], .36, label="p50")
        ax.bar(x+.18, [b['latency_p95_ms'] for b in benchmarks], .36, label="p95")
        ax.set_xticks(x, [f"{b['model']}\n{b['head']}" for b in benchmarks])
        ax.axhline(40, linestyle="--", color="red", label="40 ms / 25 FPS budget (whole sequential pipeline)")
        ax.set_ylabel("Detector wall latency (ms)")
        ax.set_title("Single GPU, serial benchmark; detector only, not full-pipeline realtime")
        ax.legend(fontsize=8)
        figure_save(fig, "detector_latency")
    fig, ax = plt.subplots(figsize=(10, 4))
    for name in MODEL_NAMES:
        path = root / "models" / name / "train/results.csv"
        if path.exists():
            with path.open(encoding="utf-8-sig") as handle:
                training = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(handle)]
            key = next((k for k in training[0] if "metrics/mAP50-95" in k), None) if training else None
            if key:
                ax.plot([float(r['epoch']) for r in training], [float(r[key])*100 for r in training], label=name)
    ax.set(xlabel="Epoch", ylabel="Validation mAP50-95 (%)", title="Training trajectories (single seed; not a convergence guarantee)")
    if ax.lines:
        ax.legend()
    figure_save(fig, "training_comparison")
    lines = ["# YOLO26s / YOLO26m — round 1", "", "## Protocol", "",
             f"Dataset: Roboflow v10, train/valid/test = 250/43/19. Image size {cfg['imgsz']}; {cfg['epochs']} epochs; seed {cfg['seed']}; batch {cfg['batch']} per model.",
             "YOLO26s and YOLO26m train concurrently on separate physical GPUs; neither job uses DDP. Evaluation, speed measurements and video rendering run serially afterward on physical GPU 0.",
             "Models use COCO pretrained weights. This is fine-tuning, not random-initialized training.", "", "## Run completeness", ""]
    for name, status in statuses.items():
        lines.append(f"- {name}: {status.get('state')}; invocation minutes = {status.get('seconds_this_invocation', 0)/60:.2f}")
    lines += ["", "## Metrics", "", "| Model | Split | Head | Class | P | R | AP50 | AP50-95 |", "|---|---|---|---|---:|---:|---:|---:|"]
    for row in rows:
        lines.append("| " + " | ".join([row['model'], row['split'], row['head'], row['class'], *[f"{row[k]*100:.2f}%" for k in ['precision','recall','ap50','ap50_95']]]) + " |")
    lines += ["", "## Detector speed (not full pipeline)", "",
              "| Model | Head | FPS | p50 ms | p95 ms |", "|---|---|---:|---:|---:|"]
    for item in benchmarks:
        lines.append(f"| {item['model']} | {item['head']} | {item['detector_fps']:.2f} | {item['latency_p50_ms']:.2f} | {item['latency_p95_ms']:.2f} |")
    lines += ["", "## Video processing", "",
              "| Model | Source | Wall FPS incl decode/render/write | Team calibration sec | H.264 encode sec | Frames with ball detection (not recall) |",
              "|---|---|---:|---:|---:|---:|"]
    for item in videos:
        lines.append(f"| {item['model']} | {item['source']} | {item['pipeline_including_decode_render_write_fps']:.2f} | {item['calibration_seconds']:.1f} | {item['h264_encode_seconds']:.1f} | {item['frames_with_ball_detection']}/{item['frames']} |")
    lines += ["", "## Interpretation and limits", "",
              "- v8x numbers came from the user's previous evidence ZIP, rounded CLI outputs on Ultralytics 8.2.63 / batch 16. New runs use a newer runtime / batch 1; small differences cannot be attributed solely to architecture.",
              "- Two evaluations of one weight file are not two independent training seeds. This round uses one seed.",
              "- Original v10 splits have source-group filename overlap. No unseen-match generalization claim is made; the demo clips are not a labeled independent test set.",
              "- Eval P/R use the evaluator-selected operating point, not the video confidence thresholds.",
              "- Accuracy evaluation is FP32. Video/latency uses configured FP16; measure exported FP16 accuracy before deployment.",
              "- Each video uses this model's best.pt for both people and ball, never the old demo weights. A missing ball marker means no qualifying detection; frames-with-ball is not recall.",
              "- Track IDs are ByteTrack IDs, not jersey numbers. Without track-ID ground truth, IDF1/HOTA/ID switches are not reported.",
              "- Team classification keeps SigLIP/UMAP/KMeans but uses seeded short-clip calibration and cached votes per track. This changes the team's inference schedule versus the original demo and is documented for speed.",
              "- Ball is displayed per frame without a persistent ball ID. No separate ball detector, trail or interpolation is used.",
              "- Detector benchmarks are PyTorch batch 1 after warm-up, GPU synchronized, and run without another training job. They are not TensorRT benchmark claims.",
              "- Full video wall FPS includes decode/render/write, excludes initial team fitting and final H.264 conversion; both extra times are saved separately.",
              "- PR/F1/confusion-matrix plots, training plots, args.yaml and results.csv are under each model directory.",
              "- best.pt and last.pt are final Ultralytics checkpoints, generally stripped of optimizer state. The newest periodic checkpoint, if present, is included as resume_checkpoint.pt with its source recorded.",
              "", "## Files", "", "Open report/index.html for the visual report. CSV/JSON contain machine-readable results. See MANIFEST.json for hashes.",
              "", "Sources: https://github.com/ultralytics/ultralytics ; https://github.com/roboflow/sports/tree/" + COMMIT]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    chart_html = "".join(f'<figure><img src="{p.name}" alt="{html.escape(p.stem)}"></figure>' for p in sorted(output.glob('*.png')))
    table_fields = fields[:8]
    table_head = "".join(f"<th>{html.escape(k)}</th>" for k in table_fields)
    table_rows = "".join("<tr>" + "".join(f"<td>{html.escape(str(row.get(k,''))) if k not in ['precision','recall','ap50','ap50_95'] else format(row[k]*100,'.2f')+'%'}</td>" for k in table_fields) + "</tr>" for row in rows)
    media_html = ""
    for item in videos:
        url = f"../models/{item['model']}/videos/{item['video']}"
        media_html += f'<h3>{html.escape(item["model"] + " / " + item["source"])}</h3><video controls preload="metadata" src="{url}"></video>'
    document = f'''<!doctype html><html lang="vi"><meta charset="utf-8"><title>YOLO26 round 1</title>
<style>body{{font:16px system-ui;margin:32px auto;max-width:1200px;padding:0 20px;color:#16273b;background:#f5f8fb}}h1,h2{{color:#153d66}}figure{{margin:20px 0}}img,video{{max-width:100%;background:white;border-radius:10px}}table{{border-collapse:collapse;width:100%;background:white;font-size:13px}}td,th{{padding:8px;border:1px solid #cfdbe5;text-align:left}}pre{{white-space:pre-wrap;background:white;padding:20px;border-radius:10px}}.note{{background:#fff0ce;padding:16px;border-radius:10px}}</style>
<h1>YOLO26s / YOLO26m — round 1</h1><p>Independent GPU training, serial evaluation, trained-weight videos with foot ellipses, head IDs and yellow ball markers.</p>
<p class="note">Original v10 split; no independent-match or quantified tracking claim. Historical YOLOv8x metrics use an older runtime. Video FPS excludes upfront team fitting and H.264 transcode; see CSV/JSON for scopes.</p>
{chart_html}<h2>Metrics</h2><table><thead><tr>{table_head}</tr></thead><tbody>{table_rows}</tbody></table>
<h2>Videos</h2>{media_html}<h2>Full report</h2><pre>{html.escape(chr(10).join(lines))}</pre></html>'''
    (output / "index.html").write_text(document, encoding="utf-8")
    print(f"[report] {output / 'index.html'}", flush=True)


def package(root, cfg):
    """Whitelist outputs; never zip raw dataset, environment, pretrained cache or API key."""
    report(root, cfg)
    members = {}
    allowed_suffixes = {".json", ".csv", ".yaml", ".yml", ".md", ".html", ".png", ".jpg", ".jpeg", ".svg", ".log", ".txt", ".py", ".mp4"}
    for folder in ["report", "evidence", "logs"]:
        for path in (root / folder).rglob("*"):
            if path.is_file() and path.suffix.lower() in allowed_suffixes:
                members[path.relative_to(root).as_posix()] = path
    for filename in ["config.json", "round1.py", "requirements.txt", "baseline_yolov8x.json", "README.md"]:
        path = root / filename
        if path.is_file():
            members[filename] = path
    completeness = {}
    for name in MODEL_NAMES:
        folder = root / "models" / name
        for path in folder.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in allowed_suffixes or "temporary" in path.name:
                continue
            # Never include user upload paths or copies of secrets in this tree.
            members[path.relative_to(root).as_posix()] = path
        weights = folder / "train/weights"
        for filename in ["best.pt", "last.pt"]:
            if (weights / filename).is_file():
                members[f"models/{name}/train/weights/{filename}"] = weights / filename
        periodic = sorted(weights.glob("epoch*.pt"), key=lambda p: int(p.stem.replace("epoch", "")))
        if periodic:
            members[f"models/{name}/train/weights/resume_checkpoint.pt"] = periodic[-1]
        completeness[name] = {
            "training_complete": (folder / "train_status.json").exists() and read(folder / "train_status.json").get("state") == "complete",
            "best_present": (weights / "best.pt").is_file(), "last_present": (weights / "last.pt").is_file(),
            "evaluation_present": (folder / "evaluation.json").is_file(), "benchmark_present": (folder / "benchmark.json").is_file(),
            "videos": len(list((folder / "videos").glob("*_ellipse_ball.mp4"))),
            "resume_checkpoint_source": periodic[-1].name if periodic else None}
    complete = all(v["training_complete"] and v["best_present"] and v["last_present"] and v["evaluation_present"]
                   and v["benchmark_present"] and v["videos"] == len(cfg["videos"]) for v in completeness.values())
    manifest = {"complete": complete, "models": completeness,
                "files": [{"archive_path": name, "bytes": path.stat().st_size, "sha256": sha(path)} for name, path in sorted(members.items())],
                "excluded": ["API key", "private notebook source", "Python environments", "raw dataset", "pretrained model cache", "raw input videos"]}
    save(root / "MANIFEST.json", manifest)
    members["MANIFEST.json"] = root / "MANIFEST.json"
    suffix = "results" if complete else "PARTIAL_results"
    archive = root.parent / f"{root.name}_{suffix}.zip"
    temporary = archive.with_suffix(".zip.part")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as handle:
        for member, path in sorted(members.items()):
            handle.write(path, member)
    with zipfile.ZipFile(temporary) as handle:
        bad = handle.testzip()
        if bad:
            raise RuntimeError(f"Archive CRC check failed: {bad}")
    temporary.replace(archive)
    save(root / "export_status.json", {"zip": str(archive), "bytes": archive.stat().st_size, "sha256": sha(archive), "complete": complete})
    print(f"[export] {'COMPLETE' if complete else 'PARTIAL'}: {archive} ({archive.stat().st_size/1024**2:.1f} MiB)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "train", "evaluate", "benchmark", "video", "report", "package"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", choices=MODEL_NAMES)
    args = parser.parse_args()
    root = args.root.resolve()
    cfg = read(root / "config.json")
    import torch
    torch.set_num_threads(cfg.get("cpu_threads", 2))
    if args.stage in {"train", "evaluate", "benchmark", "video"} and not args.model:
        parser.error("--model required for this stage")
    try:
        if args.stage == "prepare":
            prepare(root, cfg)
        elif args.stage in {"train", "evaluate", "benchmark", "video"}:
            globals()[args.stage](root, cfg, args.model)
        else:
            globals()[args.stage](root, cfg)
    except Exception as error:
        if args.model:
            save(root / "models" / args.model / f"{args.stage}_failure.json",
                 {"stage": args.stage, "type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()})
            if args.stage == "train":
                status_path = root / "models" / args.model / "train_status.json"
                status = read(status_path) if status_path.exists() else {}
                # Do not erase a previously successful status if a later invocation finds corruption.
                save(status_path, {**status, "state": "failed", "error": str(error)})
        raise


if __name__ == "__main__":
    main()
