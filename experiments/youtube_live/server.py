"""FastAPI + WebSocket server for Live YouTube & Local Video Football Tracking.

Run from project root:
    .venv\\Scripts\\python.exe -m uvicorn experiments.youtube_live.server:app --host 127.0.0.1 --port 8765
"""
from __future__ import annotations

import asyncio
import json
import re
import struct
import uuid
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from experiments.youtube_live.engine import HUB, LiveTrackingSession
from experiments.youtube_live.stream_source import FrameStream, probe_youtube

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
UPLOAD_DIR = ROOT / "outputs/youtube_live/uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DEMO_VIDEO = (
    ROOT / "outputs/ball_trail/Source.mp4"
    if (ROOT / "outputs/ball_trail/Source.mp4").exists()
    else ROOT / "outputs/ui_preview/Source_web.mp4"
)

app = FastAPI(title="CV Football · Live YouTube Tracking")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/outputs", StaticFiles(directory=str(ROOT / "outputs")), name="outputs")


@app.on_event("startup")
async def _startup_warmup():
    asyncio.create_task(asyncio.to_thread(HUB.warmup_fast))


@app.get("/")
async def index():
    return RedirectResponse(url="/outputs/ui_preview/index.html")


@app.get("/styles.css")
async def root_styles():
    return FileResponse(str(STATIC_DIR / "styles.css"))


@app.get("/app.js")
async def root_app_js():
    return FileResponse(str(STATIC_DIR / "app.js"))


@app.get("/api/health")
async def health():
    import yt_dlp

    return {
        "ok": True,
        "gpu": HUB.device_name,
        "yt_dlp": yt_dlp.version.__version__,
        "demo_exists": DEMO_VIDEO.exists(),
    }


@app.post("/api/probe")
async def api_probe(request: Request):
    try:
        body = await request.json()
        url = str(body.get("url") or "").strip()
        info = await asyncio.to_thread(probe_youtube, url)
        # Never expose temporary signed stream URL unnecessarily if only previewing metadata
        return {
            "ok": True,
            "title": info["title"],
            "duration": info["duration"],
            "is_live": info["is_live"],
            "thumbnail": info["thumbnail"],
            "uploader": info["uploader"],
        }
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@app.post("/api/upload")
async def api_upload(request: Request):
    orig = request.headers.get("X-Filename", "match.mp4")
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(orig).name)[:80] or "match.mp4"
    if not safe.lower().endswith((".mp4", ".mov", ".mkv", ".avi", ".webm")):
        safe += ".mp4"
    upload_id = f"{uuid.uuid4().hex[:10]}_{safe}"
    dest = UPLOAD_DIR / upload_id
    total = 0
    try:
        with dest.open("wb") as f:
            async for chunk in request.stream():
                total += len(chunk)
                if total > 1024 * 1024 * 1024:  # 1 GB safety cap
                    f.close()
                    dest.unlink(missing_ok=True)
                    return JSONResponse({"ok": False, "error": "Tệp quá lớn (> 1 GB)."}, status_code=413)
                f.write(chunk)
        if total == 0:
            dest.unlink(missing_ok=True)
            return JSONResponse({"ok": False, "error": "Tệp tải lên trống."}, status_code=400)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
    return {"ok": True, "upload_id": upload_id, "title": orig, "bytes": total}


def _pack_packet(meta: dict, jpeg_bytes: bytes) -> bytes:
    jbytes = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return struct.pack(">I", len(jbytes)) + jbytes + jpeg_bytes


@app.websocket("/ws/track")
async def ws_track(ws: WebSocket):
    await ws.accept()
    state: dict = {
        "stream": None,
        "session": None,
        "running": False,
        "paused": False,
        "closed": False,
        "gen": 0,
    }
    pump_task: asyncio.Task | None = None

    async def send_json(payload: dict) -> None:
        if not state["closed"]:
            try:
                await ws.send_text(json.dumps(payload, ensure_ascii=False))
            except Exception:
                pass

    def stop_current_stream() -> None:
        state["running"] = False
        state["gen"] += 1
        old = state["stream"]
        state["stream"] = None
        if old is not None:
            old.close()
        old_sess = state["session"]
        state["session"] = None
        if old_sess is not None:
            old_sess.close()

    async def pump_loop(my_gen: int, stream: FrameStream, session: LiveTrackingSession) -> None:
        try:
            while not state["closed"] and state["running"] and state["gen"] == my_gen:
                if state["paused"]:
                    await asyncio.sleep(0.05)
                    continue
                # Poll in 3s ticks: up to 27s for first frame (YouTube seek/buffering), 12s mid-stream
                max_tries = 9 if session.processed == 0 else 4
                item = None
                for attempt in range(max_tries):
                    if state["closed"] or not state["running"] or state["gen"] != my_gen or state["paused"]:
                        break
                    item = await asyncio.to_thread(stream.get_next, 3.0)
                    if item is not None or stream.eof:
                        break
                    waited = (attempt + 1) * 3
                    if session.processed == 0:
                        await send_json({
                            "type": "status",
                            "status": f"Đang tải khung đầu từ YouTube ({waited}s)...",
                        })
                if state["paused"]:
                    continue
                if item is None:
                    if state["gen"] == my_gen and not state["closed"]:
                        if stream.error:
                            await send_json({"type": "error", "error": f"FFmpeg error: {stream.error}"})
                        elif not stream.eof:
                            await send_json({
                                "type": "error",
                                "error": "Hết thời gian chờ khung hình từ YouTube (mạng chậm hoặc luồng bị treo). Hãy thử lại hoặc dùng File .mp4 dự phòng.",
                            })
                        elif session.processed == 0:
                            await send_json({
                                "type": "error",
                                "error": "Không đọc được khung hình nào từ luồng này (YouTube có thể đang chặn hoặc hết hạn link). Hãy thử lại hoặc dùng File .mp4 dự phòng.",
                            })
                        else:
                            await send_json({"type": "eof", "processed": session.processed, "dropped": stream.dropped_frames})
                    break
                f_idx, media_time, frame_bgr = item
                jpg_bytes, meta = await asyncio.to_thread(session.process_frame, f_idx, media_time, frame_bgr)
                meta["dropped"] = int(stream.dropped_frames)
                if state["closed"] or state["gen"] != my_gen:
                    break
                await ws.send_bytes(_pack_packet(meta, jpg_bytes))
                await asyncio.sleep(0)
        except WebSocketDisconnect:
            state["closed"] = True
        except Exception as exc:
            if not state["closed"] and state["gen"] == my_gen:
                await send_json({"type": "error", "error": str(exc)})
        finally:
            if state["stream"] is stream:
                state["running"] = False
                state["stream"] = None
                stream.close()

    try:
        while True:
            raw_msg = await ws.receive_text()
            msg = json.loads(raw_msg)
            cmd = str(msg.get("cmd") or "")

            if cmd == "stop":
                stop_current_stream()
                await send_json({"type": "stopped"})
                continue

            if cmd == "pause":
                state["paused"] = True
                if state["stream"] is not None:
                    state["stream"].set_paused(True)
                sess = state["session"]
                if sess is not None and len(sess.history) > 0:
                    await send_json({"type": "status", "status": "Đang soi khung hình chính xác (YOLO + NBJW)..."})
                    raw_tf = msg.get("frame_idx")
                    target_f = int(raw_tf) if raw_tf is not None else None
                    res_insp = await asyncio.to_thread(sess.inspect_at, None, target_f)
                    if res_insp is not None:
                        jpg_b, meta = res_insp
                        meta["dropped"] = int(state["stream"].dropped_frames) if state["stream"] is not None else 0
                        await ws.send_bytes(_pack_packet(meta, jpg_b))
                        await send_json({
                            "type": "paused_inspect",
                            "buffer_index": meta["buffer_index"],
                            "buffer_total": meta["buffer_total"],
                        })
                        continue
                await send_json({"type": "status", "status": "paused"})
                continue

            if cmd == "step":
                state["paused"] = True
                if state["stream"] is not None:
                    state["stream"].set_paused(True)
                sess = state["session"]
                if sess is not None and len(sess.history) > 0:
                    delta = int(msg.get("delta") or 0)
                    res_insp = await asyncio.to_thread(sess.inspect_at, delta)
                    if res_insp is not None:
                        jpg_b, meta = res_insp
                        meta["dropped"] = int(state["stream"].dropped_frames) if state["stream"] is not None else 0
                        await ws.send_bytes(_pack_packet(meta, jpg_b))
                        await send_json({
                            "type": "paused_inspect",
                            "buffer_index": meta["buffer_index"],
                            "buffer_total": meta["buffer_total"],
                        })
                continue

            if cmd == "resume":
                state["paused"] = False
                if state["stream"] is not None:
                    state["stream"].set_paused(False)
                await send_json({"type": "status", "status": "running"})
                continue

            if cmd == "set_mode":
                mode = "tactical" if msg.get("mode") == "tactical" else "fast"
                if state["session"] is not None:
                    state["session"].set_mode(mode)
                await send_json({"type": "mode", "mode": mode})
                continue

            if cmd == "set_pacing":
                drop = bool(msg.get("realtime_drop", True))
                if state["stream"] is not None:
                    state["stream"].set_realtime_drop(drop)
                await send_json({"type": "pacing", "realtime_drop": drop})
                continue

            if cmd == "relearn_teams":
                if state["session"] is not None:
                    state["session"].relearn_teams()
                await send_json({"type": "status", "status": "Đang học lại màu áo..."})
                continue

            if cmd == "pick_teams":
                state["paused"] = True
                if state["stream"] is not None:
                    state["stream"].set_paused(True)
                sess = state["session"]
                if sess is not None:
                    try:
                        raw_tf = msg.get("frame_idx")
                        target_f = int(raw_tf) if raw_tf is not None else None
                        box_a = msg.get("box_a")
                        box_b = msg.get("box_b")
                        if not box_a or not box_b:
                            raise ValueError("Thiếu tọa độ hộp cầu thủ Đội A hoặc Đội B.")
                        res_insp = await asyncio.to_thread(sess.pick_teams, target_f, box_a, box_b)
                        if res_insp is not None:
                            jpg_b, meta = res_insp
                            meta["dropped"] = int(state["stream"].dropped_frames) if state["stream"] is not None else 0
                            await ws.send_bytes(_pack_packet(meta, jpg_b))
                            await send_json({
                                "type": "paused_inspect",
                                "buffer_index": meta["buffer_index"],
                                "buffer_total": meta["buffer_total"],
                            })
                        await send_json({"type": "status", "status": "Đã khóa màu áo Đội A & Đội B thủ công!"})
                    except Exception as exc:
                        await send_json({"type": "status", "status": f"Lỗi chấm màu áo: {exc}"})
                continue

            if cmd == "reset_heatmap":
                if state["session"] is not None:
                    state["session"].reset_heatmap()
                await send_json({"type": "status", "status": "Đã reset Heatmap"})
                continue

            if cmd == "start":
                stop_current_stream()
                if pump_task is not None and not pump_task.done():
                    pump_task.cancel()
                    try:
                        await pump_task
                    except (asyncio.CancelledError, Exception):
                        pass

                source_type = str(msg.get("source_type") or "demo")
                mode = "tactical" if msg.get("mode") == "tactical" else "fast"
                start_sec = max(0.0, float(msg.get("start_sec") or 0.0))
                realtime_drop = bool(msg.get("realtime_drop", True))

                try:
                    if source_type == "youtube":
                        url = str(msg.get("url") or "").strip()
                        await send_json({"type": "status", "status": "Đang trích xuất luồng YouTube..."})
                        info = await asyncio.to_thread(probe_youtube, url)
                        title = info["title"]
                        duration = info["duration"]
                        is_live = info["is_live"]
                        stream = FrameStream(
                            info["stream_url"],
                            is_http=True,
                            start_sec=start_sec,
                            http_headers=info["http_headers"],
                            is_live=is_live,
                            realtime_drop=realtime_drop,
                        )
                    elif source_type == "upload":
                        uid = Path(str(msg.get("upload_id") or "")).name
                        fp = UPLOAD_DIR / uid
                        if not fp.exists():
                            raise FileNotFoundError("Không tìm thấy tệp video đã tải lên.")
                        title = uid
                        duration = 0.0
                        is_live = False
                        stream = FrameStream(str(fp), is_http=False, start_sec=start_sec, realtime_drop=realtime_drop)
                    else:
                        if not DEMO_VIDEO.exists():
                            raise FileNotFoundError(f"Không tìm thấy demo {DEMO_VIDEO}")
                        title = "Demo SNMOT (7 clip · 3m30s)"
                        duration = 210.0
                        is_live = False
                        stream = FrameStream(str(DEMO_VIDEO), is_http=False, start_sec=start_sec, realtime_drop=realtime_drop)
                except Exception as exc:
                    await send_json({"type": "error", "error": str(exc)})
                    continue

                session = LiveTrackingSession(mode=mode)
                state["stream"] = stream
                state["session"] = session
                state["running"] = True
                state["paused"] = False
                my_gen = state["gen"]

                await send_json({
                    "type": "started",
                    "title": title,
                    "duration": duration,
                    "is_live": is_live,
                    "mode": mode,
                    "start_sec": start_sec,
                    "gpu": HUB.device_name,
                })
                pump_task = asyncio.create_task(pump_loop(my_gen, stream, session))

    except WebSocketDisconnect:
        pass
    finally:
        state["closed"] = True
        stop_current_stream()
        if pump_task is not None and not pump_task.done():
            pump_task.cancel()
