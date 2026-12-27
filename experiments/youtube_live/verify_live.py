"""End-to-end verification client for upgraded smooth 25 FPS + Freeze-Frame Inspector."""
from __future__ import annotations

import asyncio
import json
import struct
import time
import urllib.request

import websockets


async def recv_packet(ws, timeout=60.0):
    while True:
        msg = await asyncio.wait_for(ws.recv(), timeout=timeout)
        if isinstance(msg, str):
            info = json.loads(msg)
            print("WS TEXT:", info)
            if info.get("type") == "error":
                raise RuntimeError(info["error"])
            continue
        jlen = struct.unpack(">I", msg[:4])[0]
        meta = json.loads(msg[4:4 + jlen].decode("utf-8"))
        jpg = msg[4 + jlen:]
        assert jpg[:2] == b"\xff\xd8", "Invalid JPEG magic bytes"
        return meta, jpg


async def main() -> None:
    base = "http://127.0.0.1:8765"
    for _ in range(30):
        try:
            with urllib.request.urlopen(f"{base}/api/health", timeout=2) as r:
                health = json.loads(r.read().decode("utf-8"))
                assert r.status == 200 and health["ok"]
                break
        except Exception:
            await asyncio.sleep(0.4)
    else:
        raise RuntimeError("Server did not become healthy on port 8765")
    print("HTTP OK |", health)

    uri = "ws://127.0.0.1:8765/ws/track"
    async with websockets.connect(uri, max_size=16 * 1024 * 1024) as ws:
        # 1. Smooth Stride-2 streaming in fast mode (unpaced burst test via realtime_drop=False)
        await ws.send(json.dumps({
            "cmd": "start",
            "source_type": "demo",
            "start_sec": 6.2,
            "mode": "fast",
            "realtime_drop": False,
        }))
        fast_pkts = []
        while len(fast_pkts) < 35:
            meta, _ = await recv_packet(ws)
            fast_pkts.append(meta)

        real_n = sum(1 for m in fast_pkts if not m["interpolated_frame"])
        interp_n = sum(1 for m in fast_pkts if m["interpolated_frame"])
        last_fast = fast_pkts[-1]
        assert real_n > 0 and interp_n > 0, f"Expected Stride-2 mix, got real={real_n} interp={interp_n}"
        assert last_fast["team_ready"] is True
        assert all(len(p) == 10 for p in last_fast["players"]), "Expected 10-field player tuples including conf"
        print(
            f"FAST STRIDE-2 OK | pkts={len(fast_pkts)} (real={real_n}, interp={interp_n}) "
            f"fps={last_fast['fps']} last_total={last_fast['total_ms']}ms kit={last_fast['kit_hex']} "
            f"players={len(last_fast['players'])} ball_conf={last_fast['ball_conf']}"
        )

        # 2. Freeze-frame Pause Inspector (100% real YOLO + exact synchronous NBJW + pitch_lines)
        await ws.send(json.dumps({"cmd": "pause"}))
        while True:
            insp1, jpg1 = await recv_packet(ws)
            if insp1.get("inspected"):
                break
        assert insp1["inspected"] is True and insp1["interpolated_frame"] is False
        assert insp1["has_homography"] is True, "Expected exact homography on paused tactical frame"
        assert len(insp1["pitch_lines"]) >= 1, "Expected reprojected pitch_lines on paused frame"
        print(
            f"PAUSE INSPECT OK | idx={insp1['buffer_index']}/{insp1['buffer_total']} "
            f"jpg={len(jpg1)//1024}KB yolo={insp1['yolo_ms']}ms calib={insp1['calib_ms']}ms "
            f"pitch_lines={len(insp1['pitch_lines'])} players={len(insp1['players'])}"
        )

        # 3. Single-frame Step Backward (-1)
        await ws.send(json.dumps({"cmd": "step", "delta": -1}))
        while True:
            insp2, _ = await recv_packet(ws)
            if insp2.get("inspected"):
                break
        assert insp2["inspected"] is True and insp2["buffer_index"] == insp1["buffer_index"] - 1
        print(f"STEP -1 OK | idx={insp2['buffer_index']}/{insp2['buffer_total']} media_time={insp2['media_time']}s")

        # 4. Resume & hot-swap to tactical mode (async NBJW must NEVER block main thread!)
        await ws.send(json.dumps({"cmd": "resume"}))
        await ws.send(json.dumps({"cmd": "set_mode", "mode": "tactical"}))
        tac_pkts = []
        t0 = time.perf_counter()
        while len(tac_pkts) < 25 and (time.perf_counter() - t0) < 40.0:
            meta, _ = await recv_packet(ws)
            if meta["mode"] == "tactical" and not meta["inspected"]:
                tac_pkts.append(meta)

        assert len(tac_pkts) >= 15
        max_calib_ms = max(m["calib_ms"] for m in tac_pkts)
        has_h = any(m["has_homography"] and len(m["fov"]) >= 3 for m in tac_pkts)
        last_tac = tac_pkts[-1]
        assert max_calib_ms < 15.0, f"Async NBJW blocked main thread! max calib_ms={max_calib_ms}"
        assert has_h, "Async NBJW did not populate homography within 25 frames"
        print(
            f"ASYNC TACTICAL OK | pkts={len(tac_pkts)} fps={last_tac['fps']} "
            f"max_main_calib_ms={max_calib_ms:.2f}ms homo={has_h} "
            f"fov_pts={len(last_tac['fov'])} players_with_m={sum(1 for p in last_tac['players'] if p[7] is not None)}"
        )

        await ws.send(json.dumps({"cmd": "stop"}))
        await asyncio.sleep(0.3)
    print("ALL UPGRADED VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
