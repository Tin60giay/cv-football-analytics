@echo off
cd /d "%~dp0..\.."
echo Starting CV Football Unified Studio (Offline + Live GPU) at http://127.0.0.1:8765
.venv\Scripts\python.exe -m uvicorn experiments.youtube_live.server:app --host 127.0.0.1 --port 8765
