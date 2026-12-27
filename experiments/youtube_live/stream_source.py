"""Unified YouTube / local video frame reader using yt-dlp + local FFmpeg."""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
def _resolve_ffmpeg() -> Path:
    env_p = os.environ.get("CVFOOTBALL_FFMPEG")
    if env_p:
        return Path(env_p)
    for cand in (
        ROOT / "experiments/soccernet_checkpoint_eval/qa_run/bin/ffmpeg.exe",
        ROOT / "bin/ffmpeg.exe",
    ):
        if cand.exists():
            return cand
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    return ROOT / "bin/ffmpeg.exe"


FFMPEG = _resolve_ffmpeg()
WIDTH, HEIGHT = 1280, 720
FRAME_BYTES = WIDTH * HEIGHT * 3
TARGET_FPS = 25.0
FRAME_INTERVAL = 1.0 / TARGET_FPS


def probe_youtube(url: str) -> dict:
    """Resolve direct playable URL and metadata for a YouTube URL (no download)."""
    import yt_dlp

    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("Chưa nhập link YouTube.")

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "format": (
            "bestvideo[height<=720][vcodec^=avc1]/"
            "best[height<=720][ext=mp4]/"
            "bestvideo[height<=720][ext=mp4]/"
            "bestvideo[height<=720]/"
            "best[height<=720]/"
            "best"
        ),
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(cleaned, download=False)
    if not info:
        raise ValueError("Không lấy được thông tin video từ link YouTube này.")
    if "entries" in info and info["entries"]:
        info = next((e for e in info["entries"] if e), None)
        if not info:
            raise ValueError("Playlist trống hoặc không hợp lệ.")

    req_fmts = info.get("requested_formats") or []
    stream_url = info.get("url") or (req_fmts[0].get("url") if req_fmts else None)
    http_headers = info.get("http_headers") or (req_fmts[0].get("http_headers") if req_fmts else {}) or {}
    if not stream_url:
        raise ValueError("Không tìm thấy luồng video phát trực tiếp (video có thể bị giới hạn vùng hoặc cần đăng nhập).")

    return {
        "title": str(info.get("title") or "YouTube Match"),
        "duration": float(info.get("duration") or 0.0),
        "is_live": bool(info.get("is_live")),
        "thumbnail": str(info.get("thumbnail") or ""),
        "uploader": str(info.get("uploader") or ""),
        "stream_url": str(stream_url),
        "http_headers": dict(http_headers),
    }


def _format_ffmpeg_headers(headers: dict | None) -> str:
    if not headers:
        return ""
    allow = {"user-agent", "referer", "cookie", "accept-language", "origin"}
    lines = []
    for k, v in headers.items():
        if str(k).lower() in allow and v:
            lines.append(f"{k}: {v}\r\n")
    return "".join(lines)


class FrameStream:
    """Thread-safe FFmpeg raw BGR24 frame reader supporting realtime-drop or lossless pacing."""

    def __init__(
        self,
        input_target: str,
        is_http: bool = False,
        start_sec: float = 0.0,
        http_headers: dict | None = None,
        is_live: bool = False,
        realtime_drop: bool = True,
    ) -> None:
        if not FFMPEG.exists():
            raise FileNotFoundError(f"Không tìm thấy FFmpeg local tại: {FFMPEG}")

        self.input_target = input_target
        self.is_http = is_http
        self.start_sec = max(0.0, float(start_sec or 0.0))
        self.is_live = is_live
        self._realtime_drop = bool(realtime_drop)
        self._paused = False
        self._stopped = False
        self._eof = False
        self._error: str | None = None

        self._cond = threading.Condition()
        self._queue: deque[tuple[int, float, np.ndarray]] = deque()
        self.dropped_frames = 0
        self.read_frames = 0

        cmd = [str(FFMPEG), "-hide_banner", "-loglevel", "error"]
        if is_http:
            hdr = _format_ffmpeg_headers(http_headers)
            if hdr:
                cmd += ["-headers", hdr]
            cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "3"]
        if self.start_sec > 0.0 and not is_live:
            cmd += ["-ss", f"{self.start_sec:.2f}"]
        cmd += [
            "-i",
            input_target,
            "-an",
            "-vf",
            f"fps={int(TARGET_FPS)},scale={WIDTH}:{HEIGHT}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=FRAME_BYTES * 2,
            creationflags=creationflags,
        )
        self._stderr_chunks: list[bytes] = []
        self._err_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._err_thread.start()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _drain_stderr(self) -> None:
        pipe = self._proc.stderr
        if pipe is None:
            return
        try:
            while True:
                chunk = pipe.read(4096)
                if not chunk:
                    break
                if len(self._stderr_chunks) < 16:
                    self._stderr_chunks.append(chunk)
        except Exception:
            pass

    def _read_exact(self, n: int) -> bytes | None:
        pipe = self._proc.stdout
        if pipe is None:
            return None
        buf = bytearray(n)
        view = memoryview(buf)
        got = 0
        while got < n and not self._stopped:
            try:
                chunk = pipe.readinto(view[got:])
            except Exception:
                return None
            if not chunk:
                return None
            got += chunk
        return bytes(buf) if got == n else None

    def _reader_loop(self) -> None:
        t0 = time.monotonic()
        frame_idx = 0
        try:
            while not self._stopped:
                if self._paused:
                    p_start = time.monotonic()
                    with self._cond:
                        while self._paused and not self._stopped:
                            self._cond.wait(timeout=0.05)
                    t0 += time.monotonic() - p_start
                    continue

                # Pace non-live inputs to 25 FPS (0.040s/frame) anchored after frame 0 arrives
                if not self.is_live and frame_idx > 0:
                    due = t0 + frame_idx * FRAME_INTERVAL
                    rem = due - time.monotonic()
                    if rem > 0.002:
                        time.sleep(min(rem, 0.05))
                        continue

                raw = self._read_exact(FRAME_BYTES)
                if raw is None:
                    break

                if frame_idx == 0:
                    t0 = time.monotonic()

                frame = np.frombuffer(raw, dtype=np.uint8).reshape((HEIGHT, WIDTH, 3)).copy()
                media_time = self.start_sec + frame_idx * FRAME_INTERVAL
                item = (frame_idx, media_time, frame)
                frame_idx += 1
                self.read_frames += 1

                with self._cond:
                    if self._realtime_drop:
                        # 10-frame (0.40s) ring cushion absorbs YouTube HTTP bursts cleanly
                        if len(self._queue) >= 10:
                            self._queue.popleft()
                            self.dropped_frames += 1
                        self._queue.append(item)
                        self._cond.notify_all()
                    else:
                        while len(self._queue) >= 2 and not self._stopped and not self._realtime_drop:
                            self._cond.wait(timeout=0.05)
                        if self._stopped:
                            break
                        if self._realtime_drop and len(self._queue) >= 10:
                            self._queue.popleft()
                            self.dropped_frames += 1
                        self._queue.append(item)
                        self._cond.notify_all()
        finally:
            stderr_txt = b"".join(self._stderr_chunks).decode("utf-8", errors="ignore").strip()
            with self._cond:
                self._eof = True
                if stderr_txt and self.read_frames == 0:
                    self._error = stderr_txt.splitlines()[-1][:240]
                self._cond.notify_all()

    @property
    def error(self) -> str | None:
        return self._error

    @property
    def eof(self) -> bool:
        return self._eof

    def set_paused(self, paused: bool) -> None:
        with self._cond:
            self._paused = bool(paused)
            self._cond.notify_all()

    def set_realtime_drop(self, flag: bool) -> None:
        with self._cond:
            new_flag = bool(flag)
            if new_flag and not self._realtime_drop and len(self._queue) > 10:
                while len(self._queue) > 10:
                    self._queue.popleft()
                    self.dropped_frames += 1
            self._realtime_drop = new_flag
            self._cond.notify_all()

    def get_next(self, timeout: float = 5.0) -> tuple[int, float, np.ndarray] | None:
        deadline = time.monotonic() + timeout
        with self._cond:
            while not self._stopped:
                if self._paused:
                    self._cond.wait(timeout=0.05)
                    continue
                if self._queue:
                    item = self._queue.popleft()
                    self._cond.notify_all()
                    return item
                if self._eof:
                    return None
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                self._cond.wait(timeout=min(rem, 0.1))
            return None

    def close(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        try:
            if self._proc.poll() is None:
                self._proc.kill()
        except Exception:
            pass
        for p in (self._proc.stdout, self._proc.stderr):
            try:
                if p is not None:
                    p.close()
            except Exception:
                pass
        try:
            self._proc.wait(timeout=2.0)
        except Exception:
            pass
