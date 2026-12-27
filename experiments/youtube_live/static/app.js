/* =========================================================
   CV FOOTBALL · LIVE YOUTUBE TRACKING STUDIO (CLIENT)
   Binary WebSocket decoder + 4 football themes + live minimap
   ========================================================= */
(() => {
  'use strict';

  const BACKEND_HOST = '127.0.0.1:8765';
  const ON_BACKEND = (location.protocol === 'http:' || location.protocol === 'https:') && location.host === BACKEND_HOST;
  const API_BASE = ON_BACKEND ? '' : `http://${BACKEND_HOST}`;
  const WS_URL = ON_BACKEND
    ? `${location.protocol === 'https:' ? 'wss:' : 'ws:'}//${location.host}/ws/track`
    : `ws://${BACKEND_HOST}/ws/track`;

  const VW = 1280, VH = 720;
  const MM_W = 525, MM_H = 340;
  const PITCH_W = 105, PITCH_H = 68;
  const HEAT_W = 52, HEAT_H = 34;
  const VOR_W = 210, VOR_H = 136;
  const VOR_MAX_R = 15.5, VOR_MAX_R2 = VOR_MAX_R * VOR_MAX_R;

  const THEMES = {
    'turf-chalk': {
      name: 'PITCHVISION',
      sub: 'Matchday Editorial · Live YouTube & MP4 Tracking',
      logo: `<svg viewBox="0 0 64 64" fill="none"><rect x="2" y="2" width="60" height="60" fill="#F2F5F0" stroke="#10241A" stroke-width="2.5"/><path d="M10 20V10H20M44 10H54V20M54 44V54H44M20 54H10V44" stroke="#0F7A43" stroke-width="3"/><line x1="32" y1="8" x2="32" y2="56" stroke="#10241A" stroke-width="2"/><circle cx="32" cy="32" r="14" stroke="#10241A" stroke-width="2.5"/><circle cx="32" cy="32" r="5" fill="#E6A800" stroke="#10241A" stroke-width="2"/></svg>`,
      pitchBg: '#16653E', pitchStripe: '#145C38', pitchLine: 'rgba(242,245,240,0.88)',
      teamA: '#1B5CFF', teamB: '#D93025', vorA: [36, 138, 255], vorB: [255, 68, 102],
      vorNeutral: 'rgba(8,20,15,0.14)', vorContour: [255, 255, 255, 190], vorAlpha: 50,
      ball: '#FFE033', cyan: '#18C6D8', interp: '#E138A6', multi: '#F76707', dead: '#8B9B91', outline: '#0F1A14', notebook: false
    },
    'stadium-night': {
      name: 'CV//PITCH',
      sub: 'Stadium Night Broadcast · Live YouTube & MP4 Tracking',
      logo: `<svg viewBox="0 0 64 64" fill="none"><path d="M12 8H52L58 18V36C58 47 45 55 32 59C19 55 6 47 6 36V18L12 8Z" fill="#0D2018" stroke="#00E676" stroke-width="2.5"/><path d="M14 42C24 22 40 20 50 18" stroke="#00E676" stroke-width="3" stroke-dasharray="4 3" stroke-linecap="round"/><circle cx="43" cy="22" r="8" fill="#FFE033" stroke="#07130E" stroke-width="2"/><path d="M16 44L26 44" stroke="#38BDF8" stroke-width="2.5"/><path d="M30 44L46 44" stroke="#FF4D5A" stroke-width="2.5"/></svg>`,
      pitchBg: '#0E2E20', pitchStripe: '#113827', pitchLine: 'rgba(209,250,229,0.72)',
      teamA: '#38BDF8', teamB: '#FF4D5A', vorA: [56, 189, 248], vorB: [255, 77, 112],
      vorNeutral: 'rgba(4,10,8,0.14)', vorContour: [255, 255, 255, 185], vorAlpha: 48,
      ball: '#FFE033', cyan: '#20DDF5', interp: '#F472B6', multi: '#FF9947', dead: '#4A6357', outline: '#06110C', notebook: false
    },
    'touchline-led': {
      name: 'TOUCHLINE',
      sub: 'Fourth Official LED Board · Live YouTube & MP4 Tracking',
      logo: `<svg viewBox="0 0 64 64" fill="none"><rect x="4" y="8" width="56" height="48" fill="#111613" stroke="#FFB800" stroke-width="3"/><rect x="9" y="13" width="46" height="38" fill="#090D0A" stroke="#26332A" stroke-width="1.5"/><path d="M16 26H32M27 20L33 26L27 32" stroke="#22C55E" stroke-width="3"/><path d="M48 38H32M37 32L31 38L37 44" stroke="#EF4444" stroke-width="3"/><rect x="29" y="29" width="6" height="6" fill="#FFB800"/></svg>`,
      pitchBg: '#0E4230', pitchStripe: '#0C3828', pitchLine: 'rgba(245,240,225,0.82)',
      teamA: '#3B82F6', teamB: '#EF4444', vorA: [59, 165, 255], vorB: [255, 78, 92],
      vorNeutral: 'rgba(6,14,11,0.14)', vorContour: [255, 255, 255, 185], vorAlpha: 52,
      ball: '#FFD23F', cyan: '#22C55E', interp: '#EC4899', multi: '#F97316', dead: '#5B6158', outline: '#0A0D0B', notebook: false
    },
    'tactical-notebook': {
      name: 'MATCHLAB',
      sub: "Coach's Tactical Board · Live YouTube & MP4 Tracking",
      logo: `<svg viewBox="0 0 64 64" fill="none"><rect x="4" y="10" width="56" height="44" fill="#FAF9F5" stroke="#1E352B" stroke-width="2.5"/><line x1="32" y1="10" x2="32" y2="54" stroke="#1E352B" stroke-width="1.5" stroke-dasharray="3 3"/><circle cx="32" cy="32" r="9" stroke="#1E352B" stroke-width="1.5"/><path d="M13 21L21 29M21 21L13 29" stroke="#0057D9" stroke-width="2.5"/><circle cx="46" cy="40" r="5" stroke="#D93025" stroke-width="2.5"/><path d="M21 29Q32 42 40 39" stroke="#D97706" stroke-width="2.2" stroke-dasharray="4 3"/><circle cx="47" cy="21" r="3.8" fill="#1E352B"/></svg>`,
      pitchBg: '#FAF9F5', pitchStripe: '#F3F1E9', pitchLine: '#1E352B',
      teamA: '#0057D9', teamB: '#D93025', vorA: [0, 87, 217], vorB: [217, 48, 37],
      vorNeutral: null, vorContour: [30, 53, 43, 180], vorAlpha: 42,
      ball: '#D97706', cyan: '#0284C7', interp: '#A21CAF', multi: '#EA580C', dead: '#9AA7A0', outline: '#1E352B', notebook: true
    }
  };

  const $ = id => document.getElementById(id);
  const stage = $('stage');
  const sctx = stage.getContext('2d');
  const minimap = $('minimap');
  const mctx = minimap.getContext('2d');
  const heatACanvas = $('heatA');
  const heatACtx = heatACanvas.getContext('2d');
  const heatBCanvas = $('heatB');
  const heatBCtx = heatBCanvas.getContext('2d');

  const vorCanvas = document.createElement('canvas');
  vorCanvas.width = VOR_W; vorCanvas.height = VOR_H;
  const vorCtx = vorCanvas.getContext('2d');
  const vorImg = vorCtx.createImageData(VOR_W, VOR_H);
  const vorWin = new Int8Array(VOR_W * VOR_H);

  const heatOff = document.createElement('canvas');
  heatOff.width = HEAT_W; heatOff.height = HEAT_H;
  const heatOffCtx = heatOff.getContext('2d');
  const heatImg = heatOffCtx.createImageData(HEAT_W, HEAT_H);

  let currentTheme = 'stadium-night';
  let currentMode = 'fast';
  let ws = null;
  let paused = false;
  let lastMeta = null;
  let lastBitmap = null;
  let distIds = [];
  let rawView = false;
  let hoveredTarget = null; // { kind: 'player'|'ball', id?: number }
  let selectedTarget = null;
  let flashTimer = null;

  // Strict FIFO decode chain + vsync-locked 25 FPS jitter buffer
  let decodeChain = Promise.resolve();
  const playQueue = [];
  let buffering = true;
  let lastDrawTs = 0;

  function clearPlayQueue() {
    while (playQueue.length) {
      const it = playQueue.shift();
      if (it && it.bmp && it.bmp.close) it.bmp.close();
    }
    buffering = true;
    lastDrawTs = 0;
  }

  function renderTick(ts) {
    requestAnimationFrame(renderTick);
    if (paused || playQueue.length === 0) return;
    if (buffering) {
      if (playQueue.length < 5) return;
      buffering = false;
      lastDrawTs = ts - 40;
    }
    // Gentle micro-pacing around exact 40.0 ms (25.00 FPS)
    const qLen = playQueue.length;
    const interval = qLen >= 12 ? 33 : qLen >= 8 ? 37 : qLen <= 2 ? 44 : 40;
    if (ts - lastDrawTs < interval) return;
    const item = playQueue.shift();
    lastDrawTs = ts;
    if (lastBitmap && lastBitmap.close) lastBitmap.close();
    lastBitmap = item.bmp;
    lastMeta = item.meta;
    setStageState('hide');
    drawAll(item.bmp, item.meta);
  }
  requestAnimationFrame(renderTick);

  const layers = {
    ball: true, zoom: true, spotlight: true, players: true, boxes: false,
    pitchlines: false, fov: true, shape: true, defline: true, voronoi: false
  };

  function applyTheme(k) {
    if (!THEMES[k]) return;
    currentTheme = k;
    document.documentElement.setAttribute('data-theme', k);
    const t = THEMES[k];
    $('brandLogo').innerHTML = t.logo;
    $('brandName').textContent = t.name;
    $('brandSub').textContent = t.sub;
    document.querySelectorAll('.theme-btn').forEach(b => b.classList.toggle('active', b.dataset.setTheme === k));
    if (lastMeta) drawAll(lastBitmap, lastMeta);
    else { drawPitchOnCtx(mctx, MM_W, MM_H, t, 4, true); drawPitchOnCtx(heatACtx, 260, 168, t, 4, true); drawPitchOnCtx(heatBCtx, 260, 168, t, 4, true); }
  }
  document.querySelectorAll('.theme-btn').forEach(b => b.addEventListener('click', () => applyTheme(b.dataset.setTheme)));

  function setModeUI(mode) {
    currentMode = mode === 'tactical' ? 'tactical' : 'fast';
    document.querySelectorAll('.mode-btn').forEach(b => b.classList.toggle('active', b.dataset.mode === currentMode));
    $('minimapOverlay').classList.toggle('hidden', currentMode === 'tactical');
    $('homoStatus').textContent = currentMode === 'tactical' ? 'Chờ dữ liệu sân...' : 'Chế độ Live Mượt';
  }

  function sendCmd(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
  }

  document.querySelectorAll('.mode-btn').forEach(b => {
    b.addEventListener('click', () => {
      const m = b.dataset.mode;
      setModeUI(m);
      sendCmd({ cmd: 'set_mode', mode: m });
    });
  });
  $('btnSwitchTactical').addEventListener('click', () => {
    setModeUI('tactical');
    sendCmd({ cmd: 'set_mode', mode: 'tactical' });
  });

  document.querySelectorAll('.layer-chip[data-layer]').forEach(chip => {
    chip.addEventListener('click', () => {
      const k = chip.dataset.layer;
      layers[k] = !layers[k];
      document.querySelectorAll(`.layer-chip[data-layer="${k}"]`).forEach(el => el.classList.toggle('active', layers[k]));
      if (lastMeta) drawAll(lastBitmap, lastMeta);
    });
  });

  $('btnRawView').addEventListener('click', () => {
    rawView = !rawView;
    $('btnRawView').classList.toggle('active', rawView);
    if (lastMeta) drawAll(lastBitmap, lastMeta);
  });

  function flashStage(sym) {
    const el = $('stageFlash');
    el.textContent = sym;
    el.classList.remove('hidden');
    void el.offsetWidth;
    el.classList.add('show');
    if (flashTimer) clearTimeout(flashTimer);
    flashTimer = setTimeout(() => {
      el.classList.remove('show');
      setTimeout(() => el.classList.add('hidden'), 180);
    }, 340);
  }

  function togglePause() {
    if (!ws || ws.readyState !== WebSocket.OPEN || !lastMeta) return;
    paused = !paused;
    $('btnPause').textContent = paused ? '▶ Phát tiếp' : '⏸ Dừng soi';
    flashStage(paused ? '⏸' : '▶');
    if (paused) {
      const exactFrameIdx = lastMeta.frame_idx;
      clearPlayQueue();
      sendCmd({ cmd: 'pause', frame_idx: exactFrameIdx });
    } else {
      selectedTarget = null;
      buffering = true;
      $('inspectBar').classList.add('hidden');
      $('minimapOverlay').classList.toggle('hidden', currentMode === 'tactical');
      sendCmd({ cmd: 'resume' });
    }
  }

  function stepFrame(delta) {
    if (!ws || ws.readyState !== WebSocket.OPEN || !lastMeta) return;
    paused = true;
    $('btnPause').textContent = '▶ Phát tiếp';
    flashStage(delta < 0 ? '⏮' : '⏭');
    sendCmd({ cmd: 'step', delta });
  }

  function hitTestStage(e) {
    if (!lastMeta) return null;
    const rect = stage.getBoundingClientRect();
    const sx = (e.clientX - rect.left) * (VW / rect.width);
    const sy = (e.clientY - rect.top) * (VH / rect.height);
    if (lastMeta.ball_xy && Math.hypot(sx - lastMeta.ball_xy[0], sy - lastMeta.ball_xy[1]) <= 20) {
      return { kind: 'ball' };
    }
    let best = null, bestArea = Infinity;
    for (const p of lastMeta.players) {
      const [tid, , , x1, y1, x2, y2] = p;
      if (sx >= x1 - 4 && sx <= x2 + 4 && sy >= y1 - 4 && sy <= y2 + 4) {
        const area = (x2 - x1) * (y2 - y1);
        if (area < bestArea) { bestArea = area; best = { kind: 'player', id: tid }; }
      }
    }
    return best;
  }

  function updateInspectDetail(target, m) {
    const detEl = $('ibDetail');
    if (!m) return;
    if (!target) {
      detEl.textContent = 'Rê chuột hoặc click lên cầu thủ / bóng để xem độ tự tin (conf) & tọa độ sân. Click vùng cỏ trống hoặc Space để phát tiếp.';
      return;
    }
    if (target.kind === 'ball') {
      const confPct = Math.round((m.ball_conf || 0) * 100);
      const xy = m.ball_xy ? `[${m.ball_xy[0]}, ${m.ball_xy[1]}] px` : '—';
      const pitch = m.ball_pitch ? `(${m.ball_pitch[0].toFixed(1)}m, ${m.ball_pitch[1].toFixed(1)}m)` : 'Chưa có H';
      detEl.textContent = `⚽ QUẢ BÓNG · Độ tự tin (conf): ${confPct}% · Tâm ảnh: ${xy} · Tọa độ sân: ${pitch}`;
      return;
    }
    const p = m.players.find(row => row[0] === target.id);
    if (!p) { detEl.textContent = 'Đối tượng không còn trong khung.'; return; }
    const [tid, tm, role, x1, y1, x2, y2, xm, ym, conf] = p;
    const roleTxt = role === 2 ? 'Trọng tài' : role === 1 ? 'Thủ môn' : 'Cầu thủ';
    const teamTxt = role === 2 ? 'Trung lập' : tm === 0 ? 'Đội A' : tm === 1 ? 'Đội B' : 'Chưa rõ đội';
    const confPct = Math.round((conf !== undefined ? conf : 0) * 100);
    const pitch = (xm !== null && ym !== null) ? `(${xm.toFixed(1)}m, ${ym.toFixed(1)}m)` : 'Chưa có H';
    detEl.textContent = `${roleTxt} ${tid >= 0 ? '#' + tid : '(mới)'} · ${teamTxt} · conf: ${confPct}% · Hộp: [${Math.round(x1)}, ${Math.round(y1)}, ${Math.round(x2)}, ${Math.round(y2)}] · Tọa độ sân: ${pitch}`;
  }

  stage.addEventListener('mousemove', e => {
    if (!lastMeta || rawView) return;
    const hit = hitTestStage(e);
    const changed = JSON.stringify(hit) !== JSON.stringify(hoveredTarget);
    hoveredTarget = hit;
    stage.style.cursor = hit ? 'crosshair' : 'pointer';
    if (changed && (paused || lastMeta.inspected)) {
      updateInspectDetail(selectedTarget || hoveredTarget, lastMeta);
      drawAll(lastBitmap, lastMeta);
    }
  });
  stage.addEventListener('mouseleave', () => {
    if (hoveredTarget) {
      hoveredTarget = null;
      if (lastMeta && (paused || lastMeta.inspected)) drawAll(lastBitmap, lastMeta);
    }
  });
  stage.addEventListener('click', e => {
    if (!lastMeta) return;
    if (!paused) {
      togglePause();
      return;
    }
    const hit = hitTestStage(e);
    if (hit) {
      selectedTarget = hit;
      updateInspectDetail(hit, lastMeta);
      drawAll(lastBitmap, lastMeta);
    } else {
      togglePause();
    }
  });

  document.addEventListener('keydown', e => {
    const tag = (e.target && e.target.tagName) || '';
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    if (e.code === 'Space' || e.key === 'k' || e.key === 'K') {
      e.preventDefault();
      togglePause();
    } else if (e.code === 'ArrowLeft') {
      e.preventDefault();
      stepFrame(-1);
    } else if (e.code === 'ArrowRight') {
      e.preventDefault();
      stepFrame(1);
    }
  });

  function parseStartSec(val) {
    const s = (val || '').trim();
    if (!s) return 0;
    if (s.includes(':')) {
      const parts = s.split(':').map(Number);
      if (parts.some(n => !Number.isFinite(n) || n < 0)) return 0;
      return parts.reduce((acc, n) => acc * 60 + n, 0);
    }
    const n = Number(s);
    return Number.isFinite(n) && n > 0 ? n : 0;
  }

  function parseUrlTimestamp(url) {
    const m = /[?&]t=([^&#]+)/i.exec(url || '');
    if (!m) return 0;
    const raw = decodeURIComponent(m[1]).toLowerCase();
    if (/^\d+(\.\d+)?$/.test(raw)) return Number(raw);
    let sec = 0;
    const h = /(\d+)h/.exec(raw), mn = /(\d+)m/.exec(raw), s = /(\d+)s/.exec(raw);
    if (h) sec += Number(h[1]) * 3600;
    if (mn) sec += Number(mn[1]) * 60;
    if (s) sec += Number(s[1]);
    return sec;
  }

  function setStageState(mode, title, desc) {
    const box = $('stageEmpty');
    const spin = $('stageSpinner');
    const icon = $('stageIcon');
    if (mode === 'hide') { box.classList.add('hidden'); return; }
    box.classList.remove('hidden');
    if (mode === 'loading') {
      spin.classList.remove('hidden');
      icon.classList.add('hidden');
    } else {
      spin.classList.add('hidden');
      icon.classList.remove('hidden');
      icon.textContent = mode === 'error' ? '⚠️' : '⚽';
    }
    if (title) $('stageTitle').textContent = title;
    if (desc) $('stageDesc').textContent = desc;
  }

  function ensureWs() {
    return new Promise((resolve, reject) => {
      if (ws && ws.readyState === WebSocket.OPEN) return resolve(ws);
      const sock = new WebSocket(WS_URL);
      sock.binaryType = 'arraybuffer';
      sock.onopen = () => { ws = sock; resolve(sock); };
      sock.onerror = () => reject(new Error('Không kết nối được server tại http://127.0.0.1:8765 — hãy bật run_youtube_live.bat.'));
      sock.onclose = () => {
        if (ws === sock) {
          ws = null;
          $('liveDot').classList.remove('on');
          $('sbStatus').textContent = 'NGẮT KẾT NỐI';
          $('btnPause').disabled = true;
          $('btnStepPrev').disabled = true;
          $('btnStepNext').disabled = true;
          $('btnStop').disabled = true;
        }
      };
      sock.onmessage = async ev => {
        if (typeof ev.data === 'string') {
          const msg = JSON.parse(ev.data);
          if (msg.type === 'status') {
            $('srcMsg').textContent = msg.status;
            if (!lastMeta) setStageState('loading', msg.status, 'Đang mở luồng video và nạp mô hình GPU...');
          } else if (msg.type === 'paused_inspect') {
            $('sbStatus').textContent = `SOI ${msg.buffer_index}/${msg.buffer_total}`;
            $('liveDot').classList.remove('on');
            $('srcMsg').textContent = `Đang dừng soi khung chính xác (${msg.buffer_index}/${msg.buffer_total}) — Dùng ←/→ để từng khung, Space hoặc click cỏ trống để phát tiếp.`;
          } else if (msg.type === 'started') {
            $('srcMsg').textContent = `Đang chạy: ${msg.title} (${msg.mode === 'tactical' ? 'V8 + NBJW Async' : 'V7 · 25 FPS mượt'})`;
            $('sbStatus').textContent = msg.is_live ? 'LIVE YOUTUBE' : 'ĐANG TRACKING';
            $('liveDot').classList.add('on');
            setStageState('loading', 'Đã kết nối luồng — Đang nạp bộ đệm mượt (0.2s)...', msg.title);
            $('btnPause').disabled = false;
            $('btnStepPrev').disabled = false;
            $('btnStepNext').disabled = false;
            $('btnPause').textContent = '⏸ Dừng soi';
            $('btnStop').disabled = false;
            $('inspectBar').classList.add('hidden');
            paused = false;
            selectedTarget = null;
            distIds = [];
            clearPlayQueue();
            setModeUI(msg.mode);
          } else if (msg.type === 'eof') {
            $('srcMsg').textContent = `Kết thúc luồng (${msg.processed} khung đã xử lý, bỏ qua ${msg.dropped} khung trễ).`;
            $('liveDot').classList.remove('on');
            $('sbStatus').textContent = 'KẾT THÚC';
            $('btnPause').disabled = true;
            if (playQueue.length > 0) buffering = false;
            if (msg.processed === 0 || (!lastMeta && playQueue.length === 0)) {
              $('btnStepPrev').disabled = true;
              $('btnStepNext').disabled = true;
              setStageState('error', 'Không nhận được khung hình từ video', 'Hãy thử bấm lại hoặc chọn File .mp4 dự phòng.');
            }
          } else if (msg.type === 'stopped') {
            clearPlayQueue();
            $('srcMsg').textContent = 'Đã dừng tracking.';
            $('liveDot').classList.remove('on');
            $('sbStatus').textContent = 'ĐÃ DỪNG';
            $('btnPause').disabled = true;
            $('btnStop').disabled = true;
          } else if (msg.type === 'error') {
            clearPlayQueue();
            $('srcMsg').textContent = `Lỗi: ${msg.error}`;
            $('liveDot').classList.remove('on');
            $('sbStatus').textContent = 'LỖI';
            setStageState('error', 'Không mở được nguồn video', msg.error);
          }
          return;
        }
        // Binary packet: [uint32 BE json_len][json][jpeg]
        const buf = ev.data;
        const view = new DataView(buf);
        const jLen = view.getUint32(0, false);
        const metaStr = new TextDecoder().decode(new Uint8Array(buf, 4, jLen));
        const meta = JSON.parse(metaStr);
        const jpgBlob = new Blob([new Uint8Array(buf, 4 + jLen)], { type: 'image/jpeg' });

        if (meta.inspected) {
          const bmp = await createImageBitmap(jpgBlob);
          if (lastBitmap && lastBitmap.close) lastBitmap.close();
          lastBitmap = bmp;
          lastMeta = meta;
          setStageState('hide');
          drawAll(bmp, meta);
          return;
        }
        if (paused) return;
        decodeChain = decodeChain.then(async () => {
          if (paused) return;
          const bmp = await createImageBitmap(jpgBlob);
          if (paused) { if (bmp.close) bmp.close(); return; }
          while (playQueue.length > 22) {
            const drop = playQueue.shift();
            if (drop && drop.bmp && drop.bmp.close) drop.bmp.close();
          }
          playQueue.push({ bmp, meta });
        }).catch(() => {});
      };
    });
  }

  async function startStream(payload) {
    try {
      setStageState('loading', 'Đang kết nối luồng video & GPU...', 'YouTube có thể mất 3–8 giây để giải mã khung đầu tiên.');
      await ensureWs();
      $('srcMsg').textContent = 'Đang khởi động luồng...';
      const urlStart = payload.url ? parseUrlTimestamp(payload.url) : 0;
      const inputStart = parseStartSec($('startSec').value);
      const finalStart = payload.start_sec !== undefined ? payload.start_sec : (inputStart || urlStart);
      sendCmd({
        cmd: 'start',
        mode: currentMode,
        realtime_drop: $('chkDrop').checked,
        ...payload,
        start_sec: finalStart
      });
    } catch (err) {
      $('srcMsg').textContent = `Lỗi: ${err.message}`;
      setStageState('error', 'Chưa kết nối được máy chủ GPU', err.message);
    }
  }

  function triggerYoutube() {
    const url = $('ytUrl').value.trim();
    if (!url) { $('srcMsg').textContent = 'Hãy dán link YouTube bóng đá trước nhé.'; return; }
    startStream({ source_type: 'youtube', url });
  }
  $('btnStartYt').addEventListener('click', triggerYoutube);
  $('ytUrl').addEventListener('keydown', e => { if (e.key === 'Enter') triggerYoutube(); });
  $('startSec').addEventListener('keydown', e => { if (e.key === 'Enter') triggerYoutube(); });

  $('btnDemo').addEventListener('click', () => {
    if (!$('startSec').value.trim()) $('startSec').value = '00:06.2';
    startStream({ source_type: 'demo', start_sec: parseStartSec($('startSec').value) || 6.2 });
  });

  $('fileUpload').addEventListener('change', async e => {
    const file = e.target.files[0];
    if (!file) return;
    $('srcMsg').textContent = `Đang tải lên ${file.name} (${(file.size / 1e6).toFixed(1)} MB)...`;
    try {
      const resp = await fetch(`${API_BASE}/api/upload`, {
        method: 'POST',
        headers: { 'X-Filename': file.name },
        body: file
      });
      const data = await resp.json();
      if (!data.ok) throw new Error(data.error || 'Tải lên thất bại');
      startStream({ source_type: 'upload', upload_id: data.upload_id, start_sec: parseStartSec($('startSec').value) });
    } catch (err) {
      $('srcMsg').textContent = `Lỗi tải file: ${err.message}`;
      setStageState('error', 'Không tải lên được tệp video', err.message);
    } finally {
      e.target.value = '';
    }
  });

  $('btnPause').addEventListener('click', togglePause);
  $('btnStepPrev').addEventListener('click', () => stepFrame(-1));
  $('btnStepNext').addEventListener('click', () => stepFrame(1));
  $('btnStop').addEventListener('click', () => {
    paused = false;
    $('inspectBar').classList.add('hidden');
    sendCmd({ cmd: 'stop' });
  });
  $('btnRelearn').addEventListener('click', () => sendCmd({ cmd: 'relearn_teams' }));
  $('btnResetHeat').addEventListener('click', () => sendCmd({ cmd: 'reset_heatmap' }));
  $('chkDrop').addEventListener('change', e => sendCmd({ cmd: 'set_pacing', realtime_drop: e.target.checked }));

  $('btnClearDist').addEventListener('click', () => {
    distIds = [];
    $('btnClearDist').textContent = '📏 Click 2 cầu thủ trên sân để đo (m)';
    $('btnClearDist').classList.remove('active-measure');
    if (lastMeta) drawAll(lastBitmap, lastMeta);
  });

  minimap.addEventListener('click', e => {
    if (!lastMeta || !lastMeta.has_homography) return;
    const rect = minimap.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * (MM_W / rect.width);
    const my = (e.clientY - rect.top) * (MM_H / rect.height);
    const pad = 4;
    const px = x => pad + x * ((MM_W - pad * 2) / PITCH_W);
    const py = y => pad + y * ((MM_H - pad * 2) / PITCH_H);
    let bestId = -1, bestD = 16;
    for (const p of lastMeta.players) {
      if (p[7] === null || p[8] === null) continue;
      const d = Math.hypot(px(p[7]) - mx, py(p[8]) - my);
      if (d < bestD) { bestD = d; bestId = p[0]; }
    }
    if (bestId === -1) distIds = [];
    else if (distIds.length === 0 || distIds.length === 2) distIds = [bestId];
    else if (bestId !== distIds[0]) distIds = [distIds[0], bestId];
    if (distIds.length === 0) {
      $('btnClearDist').textContent = '📏 Click 2 cầu thủ trên sân để đo (m)';
      $('btnClearDist').classList.remove('active-measure');
    } else if (distIds.length === 1) {
      $('btnClearDist').textContent = `📏 Đã chọn #${distIds[0]} · Chọn người thứ 2`;
      $('btnClearDist').classList.add('active-measure');
    }
    drawAll(lastBitmap, lastMeta);
  });

  function formatClock(sec) {
    const m = Math.floor(sec / 60);
    const s = (sec % 60).toFixed(2).padStart(5, '0');
    return `${String(m).padStart(2, '0')}:${s}`;
  }

  function hexToRgb(hex, fallback) {
    const m = /^#?([0-9a-f]{6})$/i.exec(hex || '');
    if (!m) return fallback;
    const v = parseInt(m[1], 16);
    return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
  }

  function convexHull(pts) {
    if (pts.length < 3) return pts.slice();
    const s = pts.slice().sort((a, b) => a[0] === b[0] ? a[1] - b[1] : a[0] - b[0]);
    const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const l = [], u = [];
    for (const p of s) { while (l.length >= 2 && cross(l[l.length - 2], l[l.length - 1], p) <= 0) l.pop(); l.push(p); }
    for (let i = s.length - 1; i >= 0; i--) { const p = s[i]; while (u.length >= 2 && cross(u[u.length - 2], u[u.length - 1], p) <= 0) u.pop(); u.push(p); }
    l.pop(); u.pop();
    return l.concat(u);
  }

  function polyArea(hull) {
    let sum = 0;
    for (let i = 0; i < hull.length; i++) {
      const a = hull[i], b = hull[(i + 1) % hull.length];
      sum += a[0] * b[1] - b[0] * a[1];
    }
    return Math.abs(sum) * 0.5;
  }

  function drawPitchOnCtx(ctx, w, h, t, pad = 4, drawLines = true) {
    const px = x => pad + x * ((w - pad * 2) / PITCH_W);
    const py = y => pad + y * ((h - pad * 2) / PITCH_H);
    const pw = v => v * ((w - pad * 2) / PITCH_W);
    const ph = v => v * ((h - pad * 2) / PITCH_H);
    ctx.fillStyle = t.pitchBg;
    ctx.fillRect(0, 0, w, h);
    const sw = w / 10;
    ctx.fillStyle = t.pitchStripe;
    for (let i = 0; i < 10; i += 2) ctx.fillRect(i * sw, 0, sw, h);
    if (!drawLines) return { px, py, pw, ph };
    ctx.save();
    ctx.strokeStyle = t.pitchLine;
    ctx.lineWidth = t.notebook ? 1.4 : 1.25;
    ctx.strokeRect(px(0), py(0), pw(PITCH_W), ph(PITCH_H));
    ctx.beginPath(); ctx.moveTo(px(PITCH_W / 2), py(0)); ctx.lineTo(px(PITCH_W / 2), py(PITCH_H)); ctx.stroke();
    ctx.beginPath(); ctx.arc(px(PITCH_W / 2), py(PITCH_H / 2), pw(9.15), 0, Math.PI * 2); ctx.stroke();
    ctx.strokeRect(px(0), py((PITCH_H - 40.32) / 2), pw(16.5), ph(40.32));
    ctx.strokeRect(px(PITCH_W - 16.5), py((PITCH_H - 40.32) / 2), pw(16.5), ph(40.32));
    ctx.strokeRect(px(0), py((PITCH_H - 18.32) / 2), pw(5.5), ph(18.32));
    ctx.strokeRect(px(PITCH_W - 5.5), py((PITCH_H - 18.32) / 2), pw(5.5), ph(18.32));
    ctx.restore();
    return { px, py, pw, ph };
  }

  function drawHeatmap(ctx, w, h, grid, rgbBase, t) {
    const mapFn = drawPitchOnCtx(ctx, w, h, t, 4, false);
    if (grid) {
      const data = heatImg.data;
      for (let i = 0; i < HEAT_W * HEAT_H; i++) {
        const val = grid[i] || 0;
        const off = i * 4;
        if (val < 10) { data[off + 3] = 0; continue; }
        const q = val / 255;
        const mix = Math.max(0, (q - 0.38) / 0.62);
        data[off] = Math.round(rgbBase[0] * (1 - mix) + 255 * mix);
        data[off + 1] = Math.round(rgbBase[1] * (1 - mix) + 250 * mix);
        data[off + 2] = Math.round(rgbBase[2] * (1 - mix) + 200 * mix);
        data[off + 3] = Math.round(val * 0.9);
      }
      heatOffCtx.putImageData(heatImg, 0, 0);
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(heatOff, mapFn.px(0), mapFn.py(0), mapFn.pw(PITCH_W), mapFn.ph(PITCH_H));
      ctx.restore();
    }
    ctx.save();
    ctx.strokeStyle = t.pitchLine;
    ctx.lineWidth = 1.1;
    ctx.strokeRect(mapFn.px(0), mapFn.py(0), mapFn.pw(PITCH_W), mapFn.ph(PITCH_H));
    ctx.beginPath(); ctx.moveTo(mapFn.px(PITCH_W / 2), mapFn.py(0)); ctx.lineTo(mapFn.px(PITCH_W / 2), mapFn.py(PITCH_H)); ctx.stroke();
    ctx.beginPath(); ctx.arc(mapFn.px(PITCH_W / 2), mapFn.py(PITCH_H / 2), mapFn.pw(9.15), 0, Math.PI * 2); ctx.stroke();
    ctx.restore();
  }

  function drawAll(bmp, m) {
    const t = THEMES[currentTheme];
    const colA = t.teamA, colB = t.teamB;

    // Header & Telemetry updates
    $('sbClock').textContent = formatClock(m.media_time || 0);
    $('sbFps').textContent = (m.fps || 0).toFixed(1);
    $('sbDet').textContent = m.detector || '—';
    $('telFps').textContent = (m.fps || 0).toFixed(1);
    $('telYolo').textContent = `${(m.yolo_ms || 0).toFixed(1)} ms`;
    $('telTrack').textContent = `${(m.track_ms || 0).toFixed(1)} ms`;
    $('telCalib').textContent = `${(m.calib_ms || 0).toFixed(1)} ms`;
    $('telCount').textContent = `${m.processed} / ${m.dropped || 0}`;
    $('telCuts').textContent = String(m.scene_cuts || 0);
    $('telView').textContent = m.is_tactical_view ? `Chiến thuật (${Math.round(m.grass_ratio * 100)}%)` : `Cận cảnh (${Math.round(m.grass_ratio * 100)}%)`;

    if (m.kit_hex && m.kit_hex.length === 2) {
      $('swA').style.background = m.kit_hex[0]; $('swATxt').textContent = m.kit_hex[0];
      $('swB').style.background = m.kit_hex[1]; $('swBTxt').textContent = m.kit_hex[1];
      $('kitBarA').style.background = m.kit_hex[0];
      $('kitBarB').style.background = m.kit_hex[1];
    } else {
      $('swATxt').textContent = `Học (${m.team_samples}/16)`;
      $('swBTxt').textContent = `Học (${m.team_samples}/16)`;
    }

    let cA = 0, cB = 0;
    for (const p of m.players) { if (p[1] === 0) cA++; else if (p[1] === 1) cB++; }
    $('sbTeamA').textContent = String(cA);
    $('sbTeamB').textContent = String(cB);

    // 1. Video Canvas
    if (bmp) sctx.drawImage(bmp, 0, 0, VW, VH);

    const activeTarget = selectedTarget || hoveredTarget;
    if (m.inspected) {
      let np = 0, ng = 0, nr = 0;
      for (const p of m.players) { if (p[2] === 0) np++; else if (p[2] === 1) ng++; else if (p[2] === 2) nr++; }
      const bTxt = m.ball_xy ? `Bóng ${Math.round((m.ball_conf || 0) * 100)}%` : 'Bóng: không thấy';
      $('inspectBar').classList.remove('hidden');
      $('ibBadge').textContent = `🔍 SOI KHUNG AI 100% · ${m.buffer_index}/${m.buffer_total}`;
      $('ibSummary').textContent = `Phát hiện: ${np} cầu thủ · ${ng} thủ môn · ${nr} trọng tài · ${bTxt} · ${m.has_homography ? 'Homography OK' : 'Không rõ H'}`;
      updateInspectDetail(activeTarget, m);
    } else if (!paused) {
      $('inspectBar').classList.add('hidden');
    }

    // Reprojected pitch lines check (Check H)
    if (!rawView && (layers.pitchlines || (m.inspected && m.has_homography && layers.pitchlines)) && m.pitch_lines && m.pitch_lines.length) {
      sctx.save();
      sctx.strokeStyle = 'rgba(0, 230, 118, 0.72)';
      sctx.lineWidth = 2;
      for (const seg of m.pitch_lines) {
        sctx.beginPath();
        seg.forEach(([lx, ly], idx) => idx ? sctx.lineTo(lx, ly) : sctx.moveTo(lx, ly));
        sctx.stroke();
      }
      sctx.restore();
    }

    const isCtrl = m.holder_id !== -1 && m.holder_team >= 0;
    if (!rawView && layers.players) {
      for (const p of m.players) {
        const [tid, tm, role, x1, y1, x2, y2, , , conf] = p;
        const cx = (x1 + x2) * 0.5;
        const rw = Math.max(12, Math.min(28, (x2 - x1) * 0.58));
        const rh = Math.max(5, rw * 0.36);
        const col = tm === 0 ? colA : tm === 1 ? colB : role === 2 ? '#eab308' : t.dead;
        const isHi = activeTarget && activeTarget.kind === 'player' && activeTarget.id === tid;

        if (layers.boxes || isHi || m.inspected) {
          sctx.save();
          sctx.strokeStyle = isHi ? '#FFFFFF' : col;
          sctx.lineWidth = isHi ? 3 : (m.inspected ? 1.4 : 1.4);
          if (m.inspected && !layers.boxes && !isHi) sctx.globalAlpha = 0.55;
          sctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
          sctx.restore();
        }
        if (isCtrl && tid === m.holder_id && !isHi) continue;
        sctx.save();
        sctx.beginPath();
        sctx.ellipse(cx, y2, rw, rh, 0, 0, Math.PI * 2);
        sctx.strokeStyle = isHi ? '#FFE033' : col;
        sctx.lineWidth = isHi ? 3 : (role === 1 ? 2.4 : 1.7);
        if (role !== 0 || tm === -1) sctx.setLineDash([4, 3]);
        sctx.stroke();
        const confTxt = (m.inspected && conf !== undefined) ? ` ${Math.round(conf * 100)}%` : '';
        const baseTag = role === 2 ? 'REF' : role === 1 ? `GK ${tid}` : (tid >= 0 ? `${tid}` : 'NEW');
        const tag = baseTag + confTxt;
        sctx.font = '700 10px Cascadia Mono, Consolas, monospace';
        const tw = sctx.measureText(tag).width + 6;
        sctx.fillStyle = isHi ? '#FFE033' : 'rgba(8,14,10,0.78)';
        sctx.fillRect(cx - tw / 2, y2 + rh + 2, tw, 13);
        sctx.fillStyle = isHi ? '#08140E' : '#FFFFFF';
        sctx.textAlign = 'center';
        sctx.fillText(tag, cx, y2 + rh + 12);
        sctx.restore();
      }
    }

    // Spotlight + running trail
    if (!rawView && layers.spotlight && isCtrl) {
      const hp = m.players.find(p => p[0] === m.holder_id);
      if (hp) {
        const [, tm, , x1, y1, x2, y2] = hp;
        const cx = (x1 + x2) * 0.5;
        const rw = Math.max(18, Math.min(36, (x2 - x1) * 0.78));
        const rh = Math.max(8, rw * 0.36);
        const tc = tm === 0 ? colA : colB;
        if (m.holder_trail && m.holder_trail.length > 1) {
          sctx.save();
          sctx.lineCap = 'round';
          for (let i = 1; i < m.holder_trail.length; i++) {
            const q = i / m.holder_trail.length;
            sctx.strokeStyle = tc; sctx.globalAlpha = 0.2 + 0.65 * q; sctx.lineWidth = 2 + 4 * q;
            sctx.beginPath(); sctx.moveTo(m.holder_trail[i - 1][0], m.holder_trail[i - 1][1]); sctx.lineTo(m.holder_trail[i][0], m.holder_trail[i][1]); sctx.stroke();
          }
          sctx.restore();
        }
        sctx.save();
        sctx.shadowColor = tc; sctx.shadowBlur = 14;
        sctx.beginPath(); sctx.ellipse(cx, y2, rw, rh, 0, 0, Math.PI * 2);
        sctx.strokeStyle = '#FFFFFF'; sctx.lineWidth = 5; sctx.stroke();
        sctx.strokeStyle = tc; sctx.lineWidth = 3; sctx.stroke();
        sctx.shadowBlur = 0;
        const topY = Math.max(26, y1 - 8);
        sctx.fillStyle = tc; sctx.strokeStyle = t.outline; sctx.lineWidth = 2;
        sctx.beginPath(); sctx.moveTo(cx, topY); sctx.lineTo(cx - 8, topY - 12); sctx.lineTo(cx + 8, topY - 12); sctx.closePath(); sctx.fill(); sctx.stroke();
        const badge = `#${m.holder_id} · ĐỘI ${tm === 0 ? 'A' : 'B'}`;
        sctx.font = '700 12px Cascadia Mono, Consolas, monospace';
        const bw = sctx.measureText(badge).width + 14;
        sctx.fillStyle = tc; sctx.fillRect(cx - bw / 2, topY - 34, bw, 20);
        sctx.strokeStyle = '#FFFFFF'; sctx.lineWidth = 1.4; sctx.strokeRect(cx - bw / 2, topY - 34, bw, 20);
        sctx.fillStyle = '#FFFFFF'; sctx.textAlign = 'center'; sctx.fillText(badge, cx, topY - 20);
        sctx.restore();
      }
    }

    // Ball trail & 2x zoom inset
    const ballCol = !m.ball_xy ? t.dead : m.multi_ball ? t.multi : m.ball_interp ? t.interp : t.ball;
    if (!rawView && layers.ball && m.ball_xy && m.ball_trail.length) {
      const [bx, by] = m.ball_xy;
      sctx.save();
      sctx.lineCap = 'round';
      for (let i = 1; i < m.ball_trail.length; i++) {
        const [ax, ay, ak] = m.ball_trail[i - 1];
        const [ux, uy, uk] = m.ball_trail[i];
        const q = i / m.ball_trail.length;
        sctx.strokeStyle = (ak || uk) ? t.interp : m.multi_ball ? t.multi : q < 0.45 ? t.cyan : t.ball;
        sctx.lineWidth = 2 + 3 * q; sctx.globalAlpha = 0.42 + 0.58 * q;
        sctx.setLineDash((ak || uk) ? [2, 8] : []);
        sctx.beginPath(); sctx.moveTo(ax, ay); sctx.lineTo(ux, uy); sctx.stroke();
      }
      sctx.setLineDash(m.ball_interp ? [6, 6] : []);
      sctx.beginPath(); sctx.arc(bx, by, 15, 0, Math.PI * 2);
      sctx.lineWidth = 5; sctx.strokeStyle = t.outline; sctx.stroke();
      sctx.lineWidth = 2.6; sctx.strokeStyle = ballCol; sctx.stroke();
      sctx.setLineDash([]);
      if (by > 34) {
        sctx.fillStyle = ballCol; sctx.strokeStyle = t.outline; sctx.lineWidth = 2;
        sctx.beginPath(); sctx.moveTo(bx, by - 20); sctx.lineTo(bx - 7, by - 31); sctx.lineTo(bx + 7, by - 31); sctx.closePath(); sctx.fill(); sctx.stroke();
      }
      if (layers.zoom && bmp) {
        const sx = Math.max(0, Math.min(bx - 56, VW - 112));
        const sy = Math.max(0, Math.min(by - 32, VH - 64));
        const left = bx > VW * 0.65 ? 24 : VW - 250;
        const top = 532;
        sctx.fillStyle = t.outline; sctx.fillRect(left - 3, top - 3, 230, 154);
        sctx.strokeStyle = ballCol; sctx.lineWidth = 1.5; sctx.strokeRect(left - 3, top - 3, 230, 154);
        sctx.drawImage(bmp, sx, sy, 112, 64, left, top, 224, 128);
        sctx.beginPath(); sctx.arc(left + 2 * (bx - sx), top + 2 * (by - sy), 20, 0, Math.PI * 2);
        sctx.lineWidth = 2.6; sctx.strokeStyle = ballCol; sctx.stroke();
        sctx.font = '700 11px Cascadia Mono, Consolas, monospace';
        sctx.fillStyle = '#FFFFFF'; sctx.fillText('CẬN CẢNH', left + 6, top + 144);
        sctx.fillStyle = ballCol; sctx.textAlign = 'right'; sctx.fillText('2×', left + 218, top + 144);
        sctx.textAlign = 'left';
      }
      sctx.restore();
    }

    const badge = $('stateBadge');
    if (m.multi_ball) { badge.dataset.state = 'multi'; badge.textContent = 'Nhiều ứng viên bóng'; }
    else if (!m.ball_xy) { badge.dataset.state = 'lost'; badge.textContent = 'Mất dấu bóng'; }
    else if (m.ball_interp) { badge.dataset.state = 'interp'; badge.textContent = 'Bóng nội suy'; }
    else { badge.dataset.state = 'live'; badge.textContent = isCtrl ? 'Kiểm soát rõ' : 'Đang bám bóng'; }

    const hpPill = $('holderPill');
    if (isCtrl) {
      hpPill.textContent = `GIỮ BÓNG #${m.holder_id} (ĐỘI ${m.holder_team === 0 ? 'A' : 'B'})`;
      hpPill.className = 'holder-pill ' + (m.holder_team === 0 ? 'active-a' : 'active-b');
    } else {
      hpPill.textContent = 'Chưa rõ người giữ';
      hpPill.className = 'holder-pill';
    }

    // 2. Minimap & Dual Heatmaps (tactical mode, OR inspected frame with exact NBJW!)
    const showMinimap = (m.mode === 'tactical') || (m.inspected && m.has_homography);
    $('minimapOverlay').classList.toggle('hidden', showMinimap);
    const mapFn = drawPitchOnCtx(mctx, MM_W, MM_H, t, 4, true);
    if (!showMinimap) return;

    $('homoStatus').textContent = m.has_homography ? 'Homography OK' : (m.is_tactical_view ? 'Đang tìm mốc sân...' : 'Tạm ẩn (góc cận cảnh)');

    if (m.ball_pitch) {
      const bx = m.ball_pitch[0];
      $('ballZone').textContent = bx < 35 ? `Bóng: 1/3 Trái (${bx}m)` : bx < 70 ? `Bóng: 1/3 Giữa (${bx}m)` : `Bóng: 1/3 Phải (${bx}m)`;
    } else {
      $('ballZone').textContent = 'Bóng: —';
    }

    const valid = m.players.filter(p => p[7] !== null && p[8] !== null && p[2] !== 2);
    const outfield = valid.filter(p => p[2] === 0 && (p[1] === 0 || p[1] === 1));

    // Voronoi (bounded by FoV & 15.5m)
    if (layers.voronoi && m.has_homography && outfield.length >= 4 && outfield.some(p => p[1] === 0) && outfield.some(p => p[1] === 1)) {
      const data = vorImg.data;
      const sx = PITCH_W / VOR_W, sy = PITCH_H / VOR_H;
      let idx = 0, wIdx = 0;
      for (let y = 0; y < VOR_H; y++) {
        const py = (y + 0.5) * sy;
        for (let x = 0; x < VOR_W; x++) {
          const px = (x + 0.5) * sx;
          let bd = Infinity, bt = -1;
          for (const p of outfield) {
            const dx = px - p[7], dy = py - p[8], d = dx * dx + dy * dy;
            if (d < bd) { bd = d; bt = p[1]; }
          }
          if (bt < 0 || bd > VOR_MAX_R2) { vorWin[wIdx++] = -1; data[idx++] = 0; data[idx++] = 0; data[idx++] = 0; data[idx++] = 0; continue; }
          vorWin[wIdx++] = bt;
          const rgb = bt === 0 ? t.vorA : t.vorB;
          const fall = 1 - 0.5 * (Math.sqrt(bd) / VOR_MAX_R);
          data[idx++] = rgb[0]; data[idx++] = rgb[1]; data[idx++] = rgb[2];
          data[idx++] = Math.round(t.vorAlpha * fall);
        }
      }
      for (let y = 1; y < VOR_H; y++) {
        for (let x = 1; x < VOR_W; x++) {
          const wi = y * VOR_W + x, w = vorWin[wi];
          if (w < 0) continue;
          const wl = vorWin[wi - 1], wu = vorWin[wi - VOR_W];
          if ((wl >= 0 && wl !== w) || (wu >= 0 && wu !== w)) {
            const o = wi * 4;
            data[o] = t.vorContour[0]; data[o + 1] = t.vorContour[1]; data[o + 2] = t.vorContour[2]; data[o + 3] = t.vorContour[3];
          }
        }
      }
      vorCtx.putImageData(vorImg, 0, 0);
      mctx.save();
      if (m.fov && m.fov.length >= 3) {
        mctx.beginPath();
        m.fov.forEach(([fx, fy], i) => i ? mctx.lineTo(mapFn.px(fx), mapFn.py(fy)) : mctx.moveTo(mapFn.px(fx), mapFn.py(fy)));
        mctx.closePath(); mctx.clip();
      }
      if (t.vorNeutral) { mctx.fillStyle = t.vorNeutral; mctx.fillRect(mapFn.px(0), mapFn.py(0), mapFn.pw(PITCH_W), mapFn.ph(PITCH_H)); }
      mctx.drawImage(vorCanvas, mapFn.px(0), mapFn.py(0), mapFn.pw(PITCH_W), mapFn.ph(PITCH_H));
      mctx.restore();
    }

    // FoV cone shading
    if (layers.fov && m.fov && m.fov.length >= 3) {
      mctx.save();
      mctx.beginPath();
      mctx.rect(mapFn.px(0), mapFn.py(0), mapFn.pw(PITCH_W), mapFn.ph(PITCH_H));
      m.fov.forEach(([fx, fy], i) => i ? mctx.lineTo(mapFn.px(fx), mapFn.py(fy)) : mctx.moveTo(mapFn.px(fx), mapFn.py(fy)));
      mctx.closePath();
      mctx.fillStyle = t.notebook ? 'rgba(30,53,43,0.10)' : 'rgba(4,12,8,0.34)';
      mctx.fill('evenodd');
      mctx.beginPath();
      m.fov.forEach(([fx, fy], i) => i ? mctx.lineTo(mapFn.px(fx), mapFn.py(fy)) : mctx.moveTo(mapFn.px(fx), mapFn.py(fy)));
      mctx.closePath();
      mctx.strokeStyle = t.notebook ? 'rgba(30,53,43,0.45)' : 'rgba(255,255,255,0.55)';
      mctx.setLineDash([5, 4]); mctx.lineWidth = 1.2; mctx.stroke();
      mctx.restore();
    }

    // Team shapes & defensive lines & live metrics table
    const cents = [null, null];
    for (const [tm, suf] of [[0, 'A'], [1, 'B']]) {
      const grp = outfield.filter(p => p[1] === tm);
      $('n' + suf).textContent = String(grp.length);
      if (grp.length < 4 || grp.length > 10) {
        $('w' + suf).textContent = '—'; $('d' + suf).textContent = '—'; $('h' + suf).textContent = '—';
        continue;
      }
      const xs = grp.map(p => p[7]), ys = grp.map(p => p[8]);
      const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
      const cx = xs.reduce((a, b) => a + b, 0) / grp.length, cy = ys.reduce((a, b) => a + b, 0) / grp.length;
      cents[tm] = [cx, cy];
      const hull = convexHull(grp.map(p => [p[7], p[8]]));
      $('w' + suf).textContent = `${(maxY - minY).toFixed(1)}m`;
      $('d' + suf).textContent = `${(maxX - minX).toFixed(1)}m`;
      $('h' + suf).textContent = `${Math.round(polyArea(hull))}m²`;
      const col = tm === 0 ? colA : colB;
      const rgb = hexToRgb(col, tm === 0 ? t.vorA : t.vorB);

      if (layers.shape) {
        mctx.save();
        mctx.beginPath();
        hull.forEach(([hx, hy], i) => i ? mctx.lineTo(mapFn.px(hx), mapFn.py(hy)) : mctx.moveTo(mapFn.px(hx), mapFn.py(hy)));
        mctx.closePath();
        mctx.fillStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},0.16)`; mctx.fill();
        mctx.strokeStyle = col; mctx.lineWidth = 1.6; mctx.stroke();
        const scx = mapFn.px(cx), scy = mapFn.py(cy);
        mctx.beginPath(); mctx.moveTo(scx - 5, scy); mctx.lineTo(scx + 5, scy); mctx.moveTo(scx, scy - 5); mctx.lineTo(scx, scy + 5); mctx.stroke();
        mctx.restore();
      }
      if (layers.defline) {
        const lx = m.defend_side && m.defend_side[String(tm)] === 1 ? maxX : minX;
        const slx = mapFn.px(lx);
        const sy0 = mapFn.py(Math.max(1.5, minY - 2.5)), sy1 = mapFn.py(Math.min(PITCH_H - 1.5, maxY + 2.5));
        mctx.save();
        mctx.strokeStyle = col; mctx.lineWidth = 2; mctx.setLineDash([6, 4]);
        mctx.beginPath(); mctx.moveTo(slx, sy0); mctx.lineTo(slx, sy1); mctx.stroke();
        mctx.setLineDash([]);
        mctx.beginPath(); mctx.moveTo(slx - 4, sy0); mctx.lineTo(slx + 4, sy0); mctx.moveTo(slx - 4, sy1); mctx.lineTo(slx + 4, sy1); mctx.stroke();
        mctx.restore();
      }
    }

    if (cents[0] && cents[1]) {
      const dm = Math.hypot(cents[0][0] - cents[1][0], cents[0][1] - cents[1][1]);
      $('centroidDist').textContent = `${dm.toFixed(1)}m`;
      if (layers.shape) {
        mctx.save(); mctx.strokeStyle = t.ball; mctx.lineWidth = 1.5; mctx.setLineDash([3, 3]);
        mctx.beginPath(); mctx.moveTo(mapFn.px(cents[0][0]), mapFn.py(cents[0][1])); mctx.lineTo(mapFn.px(cents[1][0]), mapFn.py(cents[1][1])); mctx.stroke();
        mctx.restore();
      }
    } else $('centroidDist').textContent = '—';

    // Distance tool line
    if (distIds.length === 2) {
      const p1 = valid.find(p => p[0] === distIds[0]);
      const p2 = valid.find(p => p[0] === distIds[1]);
      if (p1 && p2) {
        const dm = Math.hypot(p1[7] - p2[7], p1[8] - p2[8]);
        const x1 = mapFn.px(p1[7]), y1 = mapFn.py(p1[8]), x2 = mapFn.px(p2[7]), y2 = mapFn.py(p2[8]);
        mctx.save();
        mctx.strokeStyle = '#FFFFFF'; mctx.lineWidth = 3; mctx.beginPath(); mctx.moveTo(x1, y1); mctx.lineTo(x2, y2); mctx.stroke();
        mctx.strokeStyle = t.ball; mctx.lineWidth = 2; mctx.setLineDash([5, 4]); mctx.beginPath(); mctx.moveTo(x1, y1); mctx.lineTo(x2, y2); mctx.stroke();
        mctx.restore();
        $('btnClearDist').textContent = `× Xóa đo (#${p1[0]} ↔ #${p2[0]}: ${dm.toFixed(1)}m)`;
      }
    }

    // Player & ball dots
    for (const p of valid) {
      const sx = mapFn.px(p[7]), sy = mapFn.py(p[8]);
      const col = p[1] === 0 ? colA : p[1] === 1 ? colB : t.dead;
      mctx.save();
      if (isCtrl && p[0] === m.holder_id) {
        mctx.beginPath(); mctx.arc(sx, sy, 9.5, 0, Math.PI * 2); mctx.strokeStyle = t.ball; mctx.lineWidth = 2.4; mctx.stroke();
      }
      if (activeTarget && activeTarget.kind === 'player' && activeTarget.id === p[0]) {
        mctx.beginPath(); mctx.arc(sx, sy, 12, 0, Math.PI * 2); mctx.strokeStyle = '#FFFFFF'; mctx.lineWidth = 2.8; mctx.stroke();
      }
      mctx.beginPath(); mctx.arc(sx, sy, 5, 0, Math.PI * 2);
      mctx.fillStyle = col; mctx.fill();
      mctx.strokeStyle = p[2] === 1 ? t.ball : t.outline; mctx.lineWidth = 1.6; mctx.stroke();
      mctx.restore();
    }
    if (m.ball_pitch) {
      mctx.save();
      mctx.beginPath(); mctx.arc(mapFn.px(m.ball_pitch[0]), mapFn.py(m.ball_pitch[1]), 5, 0, Math.PI * 2);
      mctx.fillStyle = m.multi_ball ? t.multi : t.ball; mctx.fill();
      mctx.strokeStyle = t.outline; mctx.lineWidth = 1.5; mctx.stroke();
      mctx.restore();
    }

    // Dual accumulating live heatmaps
    if (m.heatmap) {
      drawHeatmap(heatACtx, 260, 168, m.heatmap['0'], t.vorA, t);
      drawHeatmap(heatBCtx, 260, 168, m.heatmap['1'], t.vorB, t);
    }
  }

  // Init & GPU health auto-polling
  let healthTimer = null;
  async function checkHealth() {
    const badge = $('gpuBadge');
    try {
      const r = await fetch(`${API_BASE}/api/health`);
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const d = await r.json();
      badge.textContent = `🟢 GPU Sẵn sàng: ${d.gpu} · yt-dlp ${d.yt_dlp}`;
      badge.classList.add('online');
      badge.classList.remove('offline');
      if (healthTimer) { clearInterval(healthTimer); healthTimer = null; }
    } catch {
      badge.textContent = '🟠 Chưa bật server (chạy run_youtube_live.bat)';
      badge.classList.add('offline');
      badge.classList.remove('online');
      if (!healthTimer) healthTimer = setInterval(checkHealth, 3000);
    }
  }

  applyTheme('stadium-night');
  setModeUI('fast');
  checkHealth();
})();
