from __future__ import annotations
import csv, gc, hashlib, importlib.metadata, json, math, os, shutil, subprocess, sys, time
from pathlib import Path
NAMES = ["ball", "goalkeeper", "player", "referee"]



class DirectoryCapture:
    """Read original JPEGs at original frame rate, without source re-encoding."""
    def __init__(self, path):
        import cv2, configparser
        self.path = Path(path)
        ini = configparser.ConfigParser()
        ini.read(self.path / 'seqinfo.ini')
        info = ini['Sequence']
        self.frames = sorted((self.path / info.get('imdir', 'img1')).glob('*' + info.get('imext', '.jpg')))
        self.position = 0
        self.props = {cv2.CAP_PROP_FPS: float(info['framerate']), cv2.CAP_PROP_FRAME_WIDTH: float(info['imwidth']),
                      cv2.CAP_PROP_FRAME_HEIGHT: float(info['imheight']), cv2.CAP_PROP_FRAME_COUNT: len(self.frames)}
        expected = int(info['seqlength'])
        if len(self.frames) != expected:
            raise ValueError(f'Incomplete sequence: {len(self.frames)}/{expected}')
    def read(self):
        import cv2
        if self.position >= len(self.frames):
            return False, None
        frame = cv2.imread(str(self.frames[self.position]))
        self.position += 1
        return frame is not None, frame
    def get(self, key):
        import cv2
        return self.position if key == cv2.CAP_PROP_POS_FRAMES else self.props.get(key, 0)
    def set(self, key, value):
        import cv2
        if key != cv2.CAP_PROP_POS_FRAMES:
            return False
        self.position = max(0, min(len(self.frames), int(value)))
        return True
    def release(self):
        pass

def open_capture(path):
    import cv2
    return DirectoryCapture(path) if Path(path).is_dir() else cv2.VideoCapture(str(path))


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
    if Path(path).is_dir():
        values = [(p.relative_to(path).as_posix(), sha(p)) for p in sorted(Path(path).rglob('*')) if p.is_file()]
        return hashlib.sha256(json.dumps(values, separators=(',', ':')).encode()).hexdigest()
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

def gpu_info():
    import torch
    return {"visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "cuda_available": torch.cuda.is_available(),
            "torch": torch.__version__, "ultralytics": importlib.metadata.version("ultralytics"),
            "python": sys.version, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_vram_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None}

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
    
    from team_classifier import TeamClassifier

    cap = open_capture(str(source))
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
    best = out / "weights/best.pt"
    model = YOLO(str(best))
    check_names(model.names)
    extra = {"nms": False} if cfg["video_head"] == "e2e" else {"nms": True}
    predictor_args = dict(imgsz=cfg["imgsz"], conf=min(cfg["person_conf"], cfg["ball_conf"]),
                          iou=0.7, device=0, quantize=16 if cfg["inference_half"] else 32, verbose=False, **extra)
    records = []
    for filename in cfg["videos"]:
        source = root / "assets" / filename
        print(f"[{name}] video {filename}: short team calibration", flush=True)
        calibration_start = time.perf_counter()
        teams, calibration = fit_teams(root, cfg, model, source, predictor_args)
        calibration_seconds = time.perf_counter() - calibration_start
        cap = open_capture(str(source))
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
        check = open_capture(str(final))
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
                  "ball_method": "Same existing checkpoint detector, class ball. Yellow circle/triangle; no separate ball model, interpolation, or invented detections.",
                  "tracking": "ByteTrack IDs within each clip, not jersey numbers or cross-camera identity. Supplementary IDF1/ID switches are computed from CSV and GT after video; HOTA not computed.",
                  "timing_scope": "GPU-serial render run. Wall FPS includes decode, predict, tracking, cached team inference, draw, resize, mp4v write; excludes upfront calibration and final H.264 transcode.",
                  "runtime": gpu_info()}
        records.append(record)
        save(destination / "video_manifest.json", records)
        print(f"[{name}] saved {final.name}; ball detected in {frames_with_ball}/{frame_count} frames (not recall)", flush=True)
        del teams
        gc.collect()
        torch.cuda.empty_cache()
