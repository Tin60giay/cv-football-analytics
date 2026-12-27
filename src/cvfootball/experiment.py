from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

from .data import NAMES, SoccerData, atomic_json, prepare_dataset, sha256


def now():
    return datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat(timespec="seconds")


class Experiment:
    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.root = Path(self.config["workspace"])
        self.run = self.root / "project_GPT/runs" / self.config["run_id"]
        self.run.mkdir(parents=True, exist_ok=True)
        previous_path = self.run / "status.json"
        self.previous_state = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.exists() else {}
        self.deadline = None
        self.runtime = {}
        self.state = dict(pid=os.getpid(), state="starting", run_dir=str(self.run), started_at=now(),
                          train_hours=self.config["train_hours"], config=str(self.config_path))
        self.lock_handle = None

    def update(self, **kwargs):
        self.state.update(kwargs)
        self.state["updated_at"] = now()
        atomic_json(self.run / "status.json", self.state)

    def lock(self):
        path = self.run / "worker.lock"
        self.lock_handle = open(path, "a+b")
        self.lock_handle.seek(0)
        if path.stat().st_size == 0:
            self.lock_handle.write(b"1")
            self.lock_handle.flush()
        self.lock_handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(self.lock_handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def metadata(self):
        import torch
        import ultralytics
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; select the CV Football GPT kernel instead of CPU Python")
        actual = {k: importlib.metadata.version(k) for k in ["torch", "torchvision", "ultralytics", "numpy", "pandas", "scipy", "opencv-python", "scikit-learn", "motmetrics"]}
        if actual["ultralytics"] != "8.4.174":
            raise RuntimeError(f"This implementation was validated against Ultralytics 8.4.174; actual={actual['ultralytics']}")
        args_copy = self.run / "config.json"
        if args_copy.exists() and json.loads(args_copy.read_text(encoding="utf-8")) != self.config:
            raise RuntimeError("Run ID already contains a different configuration; use a new run_id")
        atomic_json(args_copy, self.config)
        runtime_path = self.run / "runtime_overrides.json"
        if runtime_path.exists():
            self.runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
            for key in ("workers", "batch"):
                if key in self.runtime:
                    self.config[key] = int(self.runtime[key])
        meta = dict(created_at=now(), python=sys.executable, python_version=platform.python_version(),
                    packages=actual, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                    gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                    init_model=self.config["model_init"], init_model_sha256=sha256(self.config["model_init"]),
                    class_names=NAMES, seed=self.config["seed"], test_interpretation="game 8 is regression, not untouched test")
        atomic_json(self.run / "metadata.json", meta)
        with open(self.run / "requirements_snapshot.txt", "w", encoding="utf-8") as f:
            for dist in sorted(importlib.metadata.distributions(), key=lambda d: d.metadata["Name"].lower()):
                f.write(f"{dist.metadata['Name']}=={dist.version}\n")
        x = torch.randn(128, 128, device="cuda")
        assert torch.isfinite(x @ x).all()
        self.update(state="preparing", gpu=meta["gpu"], environment=actual)
        print(json.dumps(meta, indent=2), flush=True)

    def train(self, data_yaml, batch, smoke=False):
        import torch
        from ultralytics import YOLO
        config = self.config
        name = f"smoke_batch{batch}" if smoke else "train"
        folder = self.run / name
        model_path = Path(config["model_init"])
        resume = False
        if not smoke and (folder / "weights/last.pt").exists():
            ckpt = torch.load(folder / "weights/last.pt", map_location="cpu", weights_only=False)
            if ckpt.get("optimizer") is None:
                import pandas as pd
                history = pd.read_csv(folder / "results.csv")
                best = folder / "weights/best.pt"
                if not best.exists():
                    raise RuntimeError("Finished checkpoint has no best.pt")
                summary = dict(run_dir=str(folder), best=str(best), best_sha256=sha256(best), batch=batch,
                               epochs_done=len(history), clean_phase=self.previous_state.get("clean_phase", False),
                               elapsed_minutes=self.previous_state.get("elapsed_train_minutes", 0),
                               stopped_by_user=(self.run/"STOP_REQUESTED").exists())
                atomic_json(self.run / "training_summary.json", summary)
                return best, summary
            resume, model_path = True, folder / "weights/last.pt"
            del ckpt
        budget_hours = config["train_hours"]
        original_start = self.previous_state.get("training_started_at") if resume else None
        deadline_path = self.run / "training_deadline.json"
        if not smoke:
            if deadline_path.exists():
                deadline_info = json.loads(deadline_path.read_text(encoding="utf-8"))
                original_start = deadline_info["started_at"]
                self.deadline = deadline_info["deadline_unix"]
            elif original_start:
                self.deadline = datetime.fromisoformat(original_start).timestamp() + config["train_hours"]*3600
                atomic_json(deadline_path, dict(started_at=original_start, deadline_unix=self.deadline))
            if self.deadline:
                budget_hours = max(.00001, (self.deadline-time.time())/3600)
        model = YOLO(str(model_path))
        clock = {"started": None, "last_progress": 0., "clean": False, "epoch_seconds": [], "epoch_start": None}
        def start(trainer):
            clock["started"] = time.time()
            if not smoke and self.deadline is None:
                self.deadline = clock["started"] + config["train_hours"]*3600
                atomic_json(deadline_path, dict(started_at=now(), deadline_unix=self.deadline))
            if resume:
                print(f"RECOVERY: resume epoch {trainer.start_epoch+1}, workers={trainer.args.workers}, remaining={budget_hours:.3f} hours", flush=True)
            self.update(state="smoke_training" if smoke else "training", batch=trainer.args.batch,
                        training_started_at=original_start or now(), session_started_at=now(),
                        workers=trainer.args.workers, resumed=resume, runtime_overrides=self.runtime,
                        epoch=int(getattr(trainer, "start_epoch", 0)), train_run=str(folder),
                        main_training_started=not smoke, metrics={}, best_checkpoint=None,
                        elapsed_train_minutes=0.)
        def epoch_start(trainer):
            clock["epoch_start"] = time.time()
            if smoke or clock["started"] is None:
                return
            remaining = self.deadline-time.time()
            if not clock["clean"] and remaining <= config["clean_final_minutes"]*60:
                trainer._close_dataloader_mosaic()
                trainer.train_loader.reset()
                clock["clean"] = True
                self.update(clean_phase=True, clean_phase_started_at=now())
                print("Final clean phase: mosaic/mixup disabled", flush=True)
        def batch_end(trainer):
            if time.time()-clock["last_progress"] < 30:
                return
            clock["last_progress"] = time.time()
            elapsed = time.time()-(clock["started"] or time.time())
            if not smoke and self.deadline:
                elapsed = config["train_hours"]*3600 - (self.deadline-time.time())
            self.update(epoch=int(trainer.epoch)+1, elapsed_train_minutes=round(elapsed/60, 2),
                        gpu_memory_gb=round(torch.cuda.memory_reserved()/1e9, 3))
        def fit_end(trainer):
            if resume and trainer.args.time and time.time() < self.deadline:
                # Ultralytics estimates a session epoch count; resume needs the saved epoch offset.
                session_epochs = math.ceil(trainer.args.time*3600 / max(.001, (time.time()-trainer.train_time_start)/(trainer.epoch-trainer.start_epoch+1)))
                trainer.epochs = trainer.args.epochs = trainer.start_epoch + session_epochs
                trainer._setup_scheduler()
                trainer.scheduler.last_epoch = trainer.epoch
                if trainer.epoch+1 < trainer.epochs:
                    trainer.stop = False  # patience=0; preserve time/user stops below.
            if clock["epoch_start"]:
                clock["epoch_seconds"].append(time.time()-clock["epoch_start"])
            metrics = {k: float(v) for k, v in trainer.metrics.items() if isinstance(v, (int, float))}
            elapsed = time.time()-(clock["started"] or time.time())
            if not smoke and self.deadline:
                elapsed = config["train_hours"]*3600 - (self.deadline-time.time())
            import pandas as pd
            completed = len(pd.read_csv(trainer.csv)) if Path(trainer.csv).exists() else int(trainer.epoch)+1
            self.update(epoch=completed, elapsed_train_minutes=round(elapsed/60, 2), metrics=metrics,
                        best_checkpoint=str(trainer.best), clean_phase=clock["clean"])
            if (self.run / "STOP_REQUESTED").exists():
                trainer.stop = True
                self.update(stop_requested=True)
        model.add_callback("on_train_start", start)
        model.add_callback("on_train_epoch_start", epoch_start)
        model.add_callback("on_train_batch_end", batch_end)
        model.add_callback("on_fit_epoch_end", fit_end)
        kwargs = dict(data=str(data_yaml), imgsz=config["imgsz"], batch=batch, workers=config["workers"],
                      device=config["device"], project=str(self.run), name=name, exist_ok=resume,
                      epochs=1 if smoke else 300, patience=0, optimizer=config["optimizer"], lr0=config["lr0"],
                      momentum=.937, weight_decay=config["weight_decay"], seed=config["seed"], deterministic=True,
                      amp=True, plots=True, cache=False, mosaic=config["mosaic"], mixup=config["mixup"],
                      hsv_h=.015, hsv_s=.5, hsv_v=.3, fliplr=.5, close_mosaic=0 if smoke else 10,
                      save=True, save_period=-1, val=True, verbose=False)
        if not smoke:
            kwargs["time"] = budget_hours
        if resume:
            kwargs["resume"] = True
        model.train(**kwargs)
        actual = Path(model.trainer.save_dir)
        best = actual / "weights/best.pt"
        if not best.exists():
            raise RuntimeError("Training exited without best.pt")
        import pandas as pd
        completed = len(pd.read_csv(actual / "results.csv"))
        summary = dict(run_dir=str(actual), best=str(best), best_sha256=sha256(best), batch=int(model.trainer.args.batch),
                       epochs_done=completed, clean_phase=clock["clean"],
                       elapsed_minutes=round((config["train_hours"]*3600-(self.deadline-time.time()))/60, 2) if not smoke else round((time.time()-clock["started"])/60, 2),
                       session_elapsed_minutes=round((time.time()-clock["started"])/60, 2),
                       stopped_by_user=(self.run/"STOP_REQUESTED").exists())
        atomic_json(self.run / ("smoke_summary.json" if smoke else "training_summary.json"), summary)
        del model
        torch.cuda.empty_cache()
        return best, summary

    def post_evaluate(self, best, data_yaml, manifest, demo_limit=None):
        import pandas as pd
        from ultralytics import YOLO
        from .pipeline import demo_clip, raw_split, threshold_report, tracking_metrics
        output = self.run / ("smoke_evaluation" if demo_limit else "evaluation")
        output.mkdir(parents=True, exist_ok=True)
        self.update(state="smoke_evaluation" if demo_limit else "evaluating", evaluation_dir=str(output))
        model = YOLO(str(best))
        detection = []
        for subset, interpretation in [("val", "validation selection"), ("test", "previously used regression game 8")]:
            m=model.val(data=str(data_yaml), split=subset, imgsz=self.config["imgsz"], batch=self.config["batch"],
                        device=0, workers=self.config["workers"], project=str(output), name=f"detect_{subset}",
                        plots=True, verbose=False)
            row=dict(subset=subset,interpretation=interpretation,mAP50=float(m.box.map50),mAP50_95=float(m.box.map),
                     precision=float(m.box.mp),recall=float(m.box.mr))
            for c,a in zip(m.box.ap_class_index,m.box.ap50):row[f"AP50_{NAMES[int(c)]}"]=float(a)
            for c,a in zip(m.box.ap_class_index,m.box.ap):row[f"AP50_95_{NAMES[int(c)]}"]=float(a.mean())
            detection.append(row)
        pd.DataFrame(detection).to_csv(output/"detection_metrics.csv",index=False)
        raw,gt=raw_split(model,Path(data_yaml).parent,"val",self.config,output)
        thresholds=threshold_report(raw,gt,output)
        # Full regression raw detections are for reporting only, never threshold/model selection.
        if not demo_limit:raw_split(model,Path(data_yaml).parent,"test",self.config,output)
        data=SoccerData(self.root)
        results=[]
        clips=self.config["demo_clips"][:1] if demo_limit else self.config["demo_clips"]
        try:
            for seq in clips:
                result=demo_clip(model,data,seq,self.config,output,thresholds,max_frames=demo_limit)
                result["model"]="new_local"
                results.append(result)
                if not demo_limit:
                    old=self.root/"ket_qua_video/ket_qua_video"/f"{seq}_boxes.csv"
                    if old.exists():
                        baseline=tracking_metrics(pd.read_csv(old),data.gt(seq),result["frames"])
                        baseline.update(seq=seq,frames=result["frames"],model="saved_old_pipeline",
                                        comparison_note="different detector/training and unknown output provenance; not a tracker-only ablation")
                        results.append(baseline)
                pd.DataFrame(results).to_csv(output/"tracking_comparison.csv",index=False)
                self.update(last_demo=seq, last_tracking_metrics=result)
        finally:data.close()
        return output

    def report(self, output, training):
        import pandas as pd
        detections=pd.read_csv(output/"detection_metrics.csv")
        tracks=pd.read_csv(output/"tracking_comparison.csv")
        lines=["# Kết quả local CV Football", "", f"Run: {self.config['run_id']} · cập nhật {now()}", "",
               f"Train {training['epochs_done']} epoch, {training['elapsed_minutes']} phút; batch {training['batch']}; clean phase {training['clean_phase']}.",
               "", "Detection val/regression:", "", detections.to_markdown(index=False), "", "Tracking:", "", tracks.to_markdown(index=False), "",
               "Game 8 đã dùng trong notebook cũ: đây là regression, không phải test mới chưa được dùng để phát triển.",
               "IDF1/IDSW dùng py-motmetrics trên player+goalkeeper tại IoU >= 0.5, không phải điểm leaderboard SoccerNet.",
               "So với CSV cũ thay cả detector/train/pipeline, không kết luận lợi ích riêng của tracker từ bảng này.",
               "Bóng predicted được đánh dấu riêng và không được tính thành detection observed. Chưa có calibration nên chưa hiển thị tốc độ/mét.",
               "", "Video elip và CSV raw/people/ball nằm trong evaluation/. Checkpoint và đường cong nằm trong train/."]
        (self.run/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")

    def run_all(self, mode):
        # Prevent another worker for this run; never overwrite the running worker's status on lock failure.
        self.lock()
        keep_awake=os.name=="nt"
        if keep_awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            self.metadata()
            if mode=="prepare":
                yaml,manifest=prepare_dataset(self.config)
                atomic_json(self.run/"dataset_manifest.json",manifest)
                self.update(state="prepared",data_yaml=str(yaml),counts=manifest["counts"])
                return
            resume_existing = (self.run/"train/weights/last.pt").exists() and (self.run/"SMOKE_PASSED.json").exists()
            if mode=="smoke" or (self.config["smoke"] and not resume_existing):
                yaml,manifest=prepare_dataset(self.config,smoke=True)
                batch=self.config["batch"]
                try:
                    best,summary=self.train(yaml,batch,smoke=True)
                except Exception as e:
                    if "out of memory" not in str(e).lower() or batch<=2:raise
                    print("Smoke OOM at batch4, trying batch2 in a fresh model",flush=True)
                    import torch,gc
                    gc.collect();torch.cuda.empty_cache()
                    batch=2;best,summary=self.train(yaml,batch,smoke=True)
                self.post_evaluate(best,yaml,manifest,demo_limit=30)
                atomic_json(self.run/"SMOKE_PASSED.json",dict(completed_at=now(),batch=summary["batch"],imgsz=self.config["imgsz"]))
                if mode=="smoke":
                    self.update(state="completed",mode="smoke",message="Technical smoke passed; not an accuracy claim")
                    return
                self.config["batch"]=summary["batch"]
            self.update(state="preparing_main")
            yaml,manifest=prepare_dataset(self.config)
            atomic_json(self.run/"dataset_manifest.json",manifest)
            self.update(data_yaml=str(yaml),counts=manifest["counts"])
            best,training=self.train(yaml,self.config["batch"])
            self.update(state="trained",training_summary=training,best_checkpoint=str(best))
            output=self.post_evaluate(best,yaml,manifest)
            self.report(output,training)
            self.update(state="stopped" if training["stopped_by_user"] else "completed",completed_at=now(),report=str(self.run/"REPORT.md"))
        except Exception as e:
            self.update(state="failed",error=f"{type(e).__name__}: {e}")
            (self.run/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
            raise
        finally:
            if keep_awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            if self.lock_handle:self.lock_handle.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",required=True)
    parser.add_argument("--mode",choices=["full","smoke","prepare"],default="full")
    args=parser.parse_args()
    experiment=Experiment(args.config)
    experiment.run_all(args.mode)


if __name__=="__main__":main()
