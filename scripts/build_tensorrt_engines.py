"""Reproducible TensorRT FP16 engine builder for Live GPU Tracking (V7, V8, OSNet x1.0).

Usage (from project_GPT root, with CUDA + tensorrt-cu12<11 + onnx + onnxslim installed):
    python scripts/build_tensorrt_engines.py
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs/youtube_live/engines"


def _resolve_v8() -> Path:
    env_p = os.environ.get("CVFOOTBALL_V8_WEIGHTS")
    if env_p:
        return Path(env_p)
    local_p = ROOT / "assets/models/V8_game8_20e.pt"
    if local_p.exists():
        return local_p
    return Path.home() / "Downloads" / "V8_game8_20e.pt"


def export_yolo_engine(label: str, src: Path, name: str, imgsz: tuple[int, int]) -> None:
    from ultralytics import YOLO

    if not src.exists():
        print(f"[SKIP] {label}: weight not found at {src}")
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_pt = OUT_DIR / f"{name}.pt"
    eng_path = OUT_DIR / f"{name}.engine"
    onnx_path = OUT_DIR / f"{name}.onnx"
    shutil.copy2(src, tmp_pt)
    t0 = time.perf_counter()
    print(f"=== Exporting {label} {imgsz} FP16 -> {eng_path} ===", flush=True)
    try:
        for simp in (True, False):
            try:
                YOLO(str(tmp_pt)).export(
                    format="engine",
                    imgsz=imgsz,
                    half=True,
                    device=0,
                    simplify=simp,
                    workspace=4,
                )
                print(f"[OK] {label} saved in {time.perf_counter() - t0:.1f}s ({eng_path.stat().st_size / 1e6:.1f} MB)")
                break
            except Exception as exc:
                print(f"[WARN] {label} simplify={simp} failed: {exc}")
    finally:
        tmp_pt.unlink(missing_ok=True)
        onnx_path.unlink(missing_ok=True)


def export_osnet_engine(weights: Path) -> None:
    import tensorrt as trt
    import torch

    sys.path.insert(0, str(ROOT / "src"))
    from cvfootball.vendor.osnet import osnet_x1_0

    if not weights.exists():
        print(f"[SKIP] OSNet x1.0: weight not found at {weights}")
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = OUT_DIR / "osnet_sportsmot.onnx"
    eng_path = OUT_DIR / "osnet_sportsmot_fp16.engine"
    print(f"=== Exporting Sports OSNet x1.0 (batch 1..16..32) FP16 -> {eng_path} ===", flush=True)
    t0 = time.perf_counter()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model = osnet_x1_0(num_classes=state["classifier.weight"].shape[0], pretrained=False)
    model.load_state_dict(state, strict=True)
    model.eval().cuda()

    dummy = torch.randn(1, 3, 256, 128, device="cuda", dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["images"],
        output_names=["embeddings"],
        dynamic_axes={"images": {0: "batch"}, "embeddings": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parse failed:\n{errs}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    profile.set_shape("images", (1, 3, 256, 128), (16, 3, 256, 128), (32, 3, 256, 128))
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT build_serialized_network returned None")
    eng_path.write_bytes(serialized)
    onnx_path.unlink(missing_ok=True)
    print(f"[OK] OSNet saved in {time.perf_counter() - t0:.1f}s ({eng_path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "v7", "v8", "osnet"], default="all")
    args = ap.parse_args()
    if args.only in ("all", "v7"):
        export_yolo_engine("V7 YOLO11s", ROOT / "assets/models/detector_best34.pt", "v7_544x960_fp16", (544, 960))
    if args.only in ("all", "v8"):
        export_yolo_engine("V8 YOLO26m", _resolve_v8(), "v8_736x1280_fp16", (736, 1280))
    if args.only in ("all", "osnet"):
        export_osnet_engine(ROOT / "assets/models/osnet_sportsmot_state.pt")


if __name__ == "__main__":
    main()
