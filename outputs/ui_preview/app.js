/* =========================================================
   CV FOOTBALL · 4-THEME UI STUDIO INTERACTIVE ENGINE
   Uses real cached data from ../ball_trail/Source.mp4,
   ../ball_trail/tracks.js (`clips`), and data.js (`PREVIEW_DATA`)
   ========================================================= */
(() => {
  'use strict';

  const PITCH_W = 105;
  const PITCH_H = 68;
  const VW = 1280;
  const VH = 720;
  const MM_W = 525;
  const MM_H = 340;
  const SCALE_X = MM_W / PITCH_W;
  const SCALE_Y = MM_H / PITCH_H;
  const FPS = 25;
  const CLIP_LEN = 750;
  const TOTAL_FRAMES = CLIP_LEN * 7;

  const THEMES = {
    'turf-chalk': {
      name: 'PITCHVISION',
      sub: 'Matchday Editorial · V8 C+V · KI Ball · NBJW',
      logo: `<svg viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
        <rect x="2" y="2" width="60" height="60" fill="#F2F5F0" stroke="#10241A" stroke-width="2.5"/>
        <path d="M10 20V10H20M44 10H54V20M54 44V54H44M20 54H10V44" stroke="#0F7A43" stroke-width="3"/>
        <line x1="32" y1="8" x2="32" y2="56" stroke="#10241A" stroke-width="2"/>
        <circle cx="32" cy="32" r="14" stroke="#10241A" stroke-width="2.5"/>
        <circle cx="32" cy="32" r="5" fill="#E6A800" stroke="#10241A" stroke-width="2"/>
      </svg>`,
      pitchBg: '#16653E',
      pitchStripe: '#145C38',
      pitchLine: 'rgba(242,245,240,0.88)',
      teamA: '#1B5CFF',
      teamB: '#D93025',
      teamARgba: [27, 92, 255],
      teamBRgba: [217, 48, 37],
      vorA: [36, 138, 255],
      vorB: [255, 68, 102],
      vorNeutral: 'rgba(8, 20, 15, 0.14)',
      vorContour: [255, 255, 255, 195],
      ball: '#E6A800',
      ballBright: '#FFE033',
      cyan: '#18C6D8',
      interp: '#E138A6',
      multi: '#F76707',
      dead: '#8B9B91',
      liveOther: '#0F7A43',
      ctrl: '#E6A800',
      outline: '#0F1A14',
      voronoiAlpha: 50,
      hatchedVoronoi: false,
      ledGrid: false,
      notebook: false
    },
    'stadium-night': {
      name: 'CV//PITCH',
      sub: 'Stadium Night Broadcast · UEFA / Opta Telemetry',
      logo: `<svg viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M12 8H52L58 18V36C58 47 45 55 32 59C19 55 6 47 6 36V18L12 8Z" fill="#0D2018" stroke="#00E676" stroke-width="2.5"/>
        <path d="M14 42C24 22 40 20 50 18" stroke="#00E676" stroke-width="3" stroke-dasharray="4 3" stroke-linecap="round"/>
        <circle cx="43" cy="22" r="8" fill="#FFE033" stroke="#07130E" stroke-width="2"/>
        <path d="M40 19L46 25M40 25L46 19" stroke="#07130E" stroke-width="1.6"/>
        <path d="M16 44L26 44" stroke="#38BDF8" stroke-width="2.5"/>
        <path d="M30 44L46 44" stroke="#FF4D5A" stroke-width="2.5"/>
      </svg>`,
      pitchBg: '#0E2E20',
      pitchStripe: '#113827',
      pitchLine: 'rgba(209,250,229,0.72)',
      teamA: '#38BDF8',
      teamB: '#FF4D5A',
      teamARgba: [56, 189, 248],
      teamBRgba: [255, 77, 90],
      vorA: [56, 189, 248],
      vorB: [255, 77, 112],
      vorNeutral: 'rgba(4, 10, 8, 0.14)',
      vorContour: [255, 255, 255, 185],
      ball: '#FFE033',
      ballBright: '#FFE033',
      cyan: '#20DDF5',
      interp: '#F472B6',
      multi: '#FF9947',
      dead: '#3A5448',
      liveOther: '#00C866',
      ctrl: '#FFE033',
      outline: '#06110C',
      voronoiAlpha: 48,
      hatchedVoronoi: false,
      ledGrid: false,
      notebook: false
    },
    'touchline-led': {
      name: 'TOUCHLINE',
      sub: 'Fourth Official LED Board · Match Log Telemetry',
      logo: `<svg viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
        <rect x="4" y="8" width="56" height="48" fill="#111613" stroke="#FFB800" stroke-width="3"/>
        <rect x="9" y="13" width="46" height="38" fill="#090D0A" stroke="#26332A" stroke-width="1.5"/>
        <path d="M16 26H32M27 20L33 26L27 32" stroke="#22C55E" stroke-width="3" stroke-linecap="square"/>
        <path d="M48 38H32M37 32L31 38L37 44" stroke="#EF4444" stroke-width="3" stroke-linecap="square"/>
        <rect x="29" y="29" width="6" height="6" fill="#FFB800"/>
      </svg>`,
      pitchBg: '#0E4230',
      pitchStripe: '#0C3828',
      pitchLine: 'rgba(245,240,225,0.82)',
      teamA: '#3B82F6',
      teamB: '#EF4444',
      teamARgba: [59, 130, 246],
      teamBRgba: [239, 68, 68],
      vorA: [59, 165, 255],
      vorB: [255, 78, 92],
      vorNeutral: 'rgba(6, 14, 11, 0.14)',
      vorContour: [255, 255, 255, 190],
      ball: '#FFB800',
      ballBright: '#FFD23F',
      cyan: '#22C55E',
      interp: '#EC4899',
      multi: '#F97316',
      dead: '#5B6158',
      liveOther: '#22C55E',
      ctrl: '#FFB800',
      outline: '#0A0D0B',
      voronoiAlpha: 52,
      hatchedVoronoi: false,
      ledGrid: true,
      notebook: false
    },
    'tactical-notebook': {
      name: 'MATCHLAB',
      sub: "Coach's Tactical Board · Visible-Only Analysis",
      logo: `<svg viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
        <rect x="4" y="10" width="56" height="44" fill="#FAF9F5" stroke="#1E352B" stroke-width="2.5"/>
        <line x1="32" y1="10" x2="32" y2="54" stroke="#1E352B" stroke-width="1.5" stroke-dasharray="3 3"/>
        <circle cx="32" cy="32" r="9" stroke="#1E352B" stroke-width="1.5"/>
        <path d="M13 21L21 29M21 21L13 29" stroke="#0057D9" stroke-width="2.5" stroke-linecap="round"/>
        <circle cx="46" cy="40" r="5" stroke="#D93025" stroke-width="2.5"/>
        <path d="M21 29Q32 42 40 39" stroke="#D97706" stroke-width="2.2" stroke-dasharray="4 3"/>
        <circle cx="47" cy="21" r="3.8" fill="#1E352B"/>
      </svg>`,
      pitchBg: '#FAF9F5',
      pitchStripe: '#F3F1E9',
      pitchLine: '#1E352B',
      teamA: '#0057D9',
      teamB: '#D93025',
      teamARgba: [0, 87, 217],
      teamBRgba: [217, 48, 37],
      vorA: [0, 87, 217],
      vorB: [217, 48, 37],
      vorNeutral: null,
      vorContour: [30, 53, 43, 180],
      ball: '#D97706',
      ballBright: '#F59E0B',
      cyan: '#0284C7',
      interp: '#A21CAF',
      multi: '#EA580C',
      dead: '#9AA7A0',
      liveOther: '#2D6A4F',
      ctrl: '#D97706',
      outline: '#1E352B',
      voronoiAlpha: 42,
      hatchedVoronoi: true,
      ledGrid: false,
      notebook: true
    }
  };

  // DOM helpers
  const $ = id => document.getElementById(id);
  const video = $('video');
  const applyLocalVideoFallback = () => {
    if (!video.dataset.localFallback) {
      video.dataset.localFallback = '1';
      video.src = '../ball_trail/Source.mp4';
      video.load();
    }
  };
  video.addEventListener('error', applyLocalVideoFallback);
  if (video.error) applyLocalVideoFallback();
  const overlay = $('overlay');
  const octx = overlay.getContext('2d');
  const minimap = $('minimap');
  const mctx = minimap.getContext('2d');
  const barcode = $('barcode');
  const bctx = barcode.getContext('2d');
  const scrubber = $('scrubber');

  // Offscreen canvases for fast high-res Voronoi & Heatmap compositing
  const VOR_W = 262;
  const VOR_H = 170;
  const VOR_MAX_R = 15.5;
  const VOR_MAX_R2 = VOR_MAX_R * VOR_MAX_R;
  const vorCanvas = document.createElement('canvas');
  vorCanvas.width = VOR_W;
  vorCanvas.height = VOR_H;
  const vorCtx = vorCanvas.getContext('2d');
  const vorImg = vorCtx.createImageData(VOR_W, VOR_H);
  const vorWinners = new Int8Array(VOR_W * VOR_H);

  const heatCanvas = document.createElement('canvas');
  heatCanvas.width = PREVIEW_DATA.pitch.heatW;
  heatCanvas.height = PREVIEW_DATA.pitch.heatH;
  const heatCtx = heatCanvas.getContext('2d');
  const heatImg = heatCtx.createImageData(heatCanvas.width, heatCanvas.height);

  const heatACanvas = $('heatA');
  const heatACtx = heatACanvas.getContext('2d');
  const heatBCanvas = $('heatB');
  const heatBCtx = heatBCanvas.getContext('2d');
  const tacGraph = $('tacGraph');
  const tgCtx = tacGraph.getContext('2d');

  // State
  let currentTheme = 'turf-chalk';
  let currentClipIdx = 0;
  let lastFrame = -1;
  let waffleMode = 'ball';
  let heatMode = 'dynamic';
  let tacMetric = 'width';
  let selectedTrackId = '';
  let distIds = [];
  let replayTimer = null;
  let prevPlaybackRate = 1;
  let lastHeatRenderKey = '';
  const tacticsCache = [];
  const layers = {
    ball: true,
    zoom: true,
    spotlight: true,
    players: true,
    passes: true,
    pitchlines: false,
    fov: true,
    voronoi: false,
    shape: true,
    defline: true,
    heatmap: false
  };

  const clipData = PREVIEW_DATA.clips;
  const clipCount = clipData.length;

  // Build clip tabs
  const clipTabEls = clipData.map((c, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'clip-tab' + (idx === 0 ? ' active' : '');
    btn.textContent = String(c.clip);
    btn.title = `Nhảy tới pha tiêu biểu clip SNMOT ${c.clip}`;
    btn.onclick = () => jumpToGlobalFrame(idx * CLIP_LEN + c.start, true);
    $('clipTabs').append(btn);
    return btn;
  });

  // Pre-build 100 waffle cells
  const waffleCells = [];
  for (let i = 0; i < 100; i++) {
    const cell = document.createElement('div');
    cell.className = 'w-cell';
    $('waffleGrid').append(cell);
    waffleCells.push(cell);
  }

  // Theme switcher
  function applyTheme(themeKey) {
    if (!THEMES[themeKey]) return;
    currentTheme = themeKey;
    document.documentElement.setAttribute('data-theme', themeKey);
    const t = THEMES[themeKey];
    $('brandLogo').innerHTML = t.logo;
    $('brandName').textContent = t.name;
    $('brandSub').textContent = t.sub;
    document.querySelectorAll('.theme-btn').forEach(b => {
      b.classList.toggle('active', b.dataset.setTheme === themeKey);
    });
    renderBarcode(currentClipIdx);
    renderEditorial(currentClipIdx);
    lastHeatRenderKey = '';
    renderFrame(currentGlobalFrame(), true);
    window.dispatchEvent(new CustomEvent('cvfootball:theme', { detail: { theme: themeKey } }));
  }

  document.querySelectorAll('.theme-btn').forEach(b => {
    b.addEventListener('click', () => applyTheme(b.dataset.setTheme));
  });

  // Layer toggles (keep duplicate layer chips in sync within offlineView)
  document.querySelectorAll('#offlineView .layer-chip').forEach(chip => {
    chip.addEventListener('click', () => {
      const k = chip.dataset.layer;
      if (!(k in layers)) return;
      layers[k] = !layers[k];
      document.querySelectorAll(`#offlineView .layer-chip[data-layer="${k}"]`).forEach(el => {
        el.classList.toggle('active', layers[k]);
      });
      renderFrame(currentGlobalFrame(), true);
    });
  });

  // Waffle mode toggle
  document.querySelectorAll('.seg-btn[data-waffle]').forEach(btn => {
    btn.addEventListener('click', () => {
      waffleMode = btn.dataset.waffle;
      document.querySelectorAll('.seg-btn[data-waffle]').forEach(b => {
        b.classList.toggle('active', b.dataset.waffle === waffleMode);
      });
      renderWaffle(currentClipIdx);
    });
  });

  // Heatmap mode toggle (dynamic 0 -> t vs full 30s)
  document.querySelectorAll('.seg-btn[data-heatmode]').forEach(btn => {
    btn.addEventListener('click', () => {
      heatMode = btn.dataset.heatmode;
      document.querySelectorAll('.seg-btn[data-heatmode]').forEach(b => {
        b.classList.toggle('active', b.dataset.heatmode === heatMode);
      });
      lastHeatRenderKey = '';
      renderDualHeatmaps(currentClipIdx, currentGlobalFrame() % CLIP_LEN, THEMES[currentTheme]);
    });
  });

  // Tactical time-series metric tabs
  document.querySelectorAll('.tmetric-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      tacMetric = btn.dataset.tmetric;
      document.querySelectorAll('.tmetric-btn').forEach(b => {
        b.classList.toggle('active', b.dataset.tmetric === tacMetric);
      });
      renderTacGraph(currentClipIdx, currentGlobalFrame() % CLIP_LEN);
    });
  });

  // Player trajectory selector
  $('selTrackPath').addEventListener('change', e => {
    selectedTrackId = e.target.value;
    renderFrame(currentGlobalFrame(), true);
  });

  // Distance clear button
  function updateDistButton(text, active = false) {
    const btn = $('btnClearDist');
    btn.textContent = text;
    btn.classList.toggle('active-measure', active);
  }
  $('btnClearDist').addEventListener('click', () => {
    distIds = [];
    updateDistButton('📏 Click 2 cầu thủ trên sân để đo (m)', false);
    renderFrame(currentGlobalFrame(), true);
  });

  // Click on minimap to select 2 players and measure distance in meters
  minimap.addEventListener('click', e => {
    const rect = minimap.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * (MM_W / rect.width);
    const my = (e.clientY - rect.top) * (MM_H / rect.height);
    const pad = 4;
    const px = x => pad + x * ((MM_W - pad * 2) / PITCH_W);
    const py = y => pad + y * ((MM_H - pad * 2) / PITCH_H);
    const f = currentGlobalFrame() % CLIP_LEN;
    const framePlayers = clipData[currentClipIdx].players[f];
    let bestId = -1;
    let bestD = 16;
    for (const p of framePlayers) {
      const [tid, , , , , , , xm, ym] = p;
      if (xm === null || ym === null) continue;
      if (xm < -2 || xm > PITCH_W + 2 || ym < -2 || ym > PITCH_H + 2) continue;
      const d = Math.hypot(px(xm) - mx, py(ym) - my);
      if (d < bestD) { bestD = d; bestId = tid; }
    }
    if (bestId === -1) {
      distIds = [];
      updateDistButton('📏 Click 2 cầu thủ trên sân để đo (m)', false);
    } else if (distIds.length === 0 || distIds.length === 2) {
      distIds = [bestId];
      updateDistButton(`📏 Đã chọn #${bestId} · Chọn người thứ 2`, true);
    } else if (bestId !== distIds[0]) {
      distIds = [distIds[0], bestId];
    }
    renderFrame(currentGlobalFrame(), true);
  });

  // Click on tactical time-series graph to seek
  tacGraph.addEventListener('click', e => {
    const rect = tacGraph.getBoundingClientRect();
    const gx = (e.clientX - rect.left) * (tacGraph.width / rect.width);
    const padL = 48, padR = 16;
    const usableW = tacGraph.width - padL - padR;
    if (gx < padL || gx > padL + usableW) return;
    const q = Math.max(0, Math.min(1, (gx - padL) / usableW));
    const f = Math.round(q * (CLIP_LEN - 1));
    jumpToGlobalFrame(currentClipIdx * CLIP_LEN + f, false);
  });

  // Playback controls
  function currentGlobalFrame() {
    if (!video || !Number.isFinite(video.currentTime)) return 0;
    return Math.max(0, Math.min(TOTAL_FRAMES - 1, Math.floor(video.currentTime * FPS + 0.0001)));
  }

  function jumpToGlobalFrame(gf, autoPlay = false) {
    cancelReplayTimer();
    const clamped = Math.max(0, Math.min(TOTAL_FRAMES - 1, gf));
    video.currentTime = clamped / FPS;
    if (autoPlay) video.play().catch(() => {});
  }

  function cancelReplayTimer() {
    if (replayTimer) {
      clearTimeout(replayTimer);
      replayTimer = null;
      video.playbackRate = prevPlaybackRate;
      $('selRate').value = String(prevPlaybackRate);
    }
  }

  $('btnPlay').addEventListener('click', () => {
    if (video.paused) video.play().catch(() => {});
    else video.pause();
  });

  video.addEventListener('play', () => { $('btnPlay').textContent = '⏸ Tạm dừng'; });
  video.addEventListener('pause', () => { $('btnPlay').textContent = '▶ Phát'; });

  $('selRate').addEventListener('change', e => {
    cancelReplayTimer();
    const r = Number(e.target.value);
    prevPlaybackRate = r;
    video.playbackRate = r;
  });

  $('btnReplay').addEventListener('click', () => {
    const startOfClip = currentClipIdx * CLIP_LEN;
    const target = Math.max(startOfClip, currentGlobalFrame() - 3 * FPS);
    if (!replayTimer) prevPlaybackRate = Number($('selRate').value) || 1;
    else clearTimeout(replayTimer);
    video.playbackRate = 0.5;
    $('selRate').value = '0.5';
    video.currentTime = target / FPS;
    video.play().catch(() => {});
    replayTimer = setTimeout(() => {
      replayTimer = null;
      video.playbackRate = prevPlaybackRate;
      $('selRate').value = String(prevPlaybackRate);
    }, 4000);
  });

  scrubber.addEventListener('input', () => {
    const f = Number(scrubber.value);
    jumpToGlobalFrame(currentClipIdx * CLIP_LEN + f, false);
  });

  barcode.addEventListener('click', e => {
    const rect = barcode.getBoundingClientRect();
    const q = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const f = Math.floor(q * (CLIP_LEN - 1));
    jumpToGlobalFrame(currentClipIdx * CLIP_LEN + f, false);
  });

  // Geometry helper: Andrew's monotone chain convex hull
  function convexHull(pts) {
    if (pts.length < 3) return pts.slice();
    const sorted = pts.slice().sort((a, b) => a[0] === b[0] ? a[1] - b[1] : a[0] - b[0]);
    const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lower = [];
    for (const p of sorted) {
      while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
      lower.push(p);
    }
    const upper = [];
    for (let i = sorted.length - 1; i >= 0; i--) {
      const p = sorted[i];
      while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
      upper.push(p);
    }
    lower.pop();
    upper.pop();
    return lower.concat(upper);
  }

  // Build camera-compensated 20-frame foot trail for a specific player track_id
  function buildPlayerTrail(cData, trackId, frameIdx, maxLen = 20) {
    const trail = [];
    let startF = Math.max(0, frameIdx - maxLen + 1);
    const raw = [];
    for (let f = frameIdx; f >= startF; f--) {
      const found = cData.players[f].find(p => p[0] === trackId);
      if (!found) break;
      const cx = (found[3] + found[5]) * 0.5;
      const cy = found[6];
      raw.push({ f, x: cx, y: cy });
    }
    raw.reverse();
    if (!raw.length) return trail;
    // Forward-warp older positions through gmc[f] into current frameIdx coordinates
    let pts = [];
    for (let i = 0; i < raw.length; i++) {
      const cur = raw[i];
      if (pts.length) {
        const m = cData.gmc[cur.f];
        pts = pts.map(([px, py]) => [
          m[0] * px + m[1] * py + m[2],
          m[3] * px + m[4] * py + m[5]
        ]);
        const prev = pts[pts.length - 1];
        if (Math.hypot(prev[0] - cur.x, prev[1] - cur.y) > 90) pts = [];
      }
      pts.push([cur.x, cur.y]);
    }
    return pts;
  }

  // Render barcode timeline for clip
  function renderBarcode(cIdx) {
    const t = THEMES[currentTheme];
    const poss = clipData[cIdx].poss;
    bctx.clearRect(0, 0, CLIP_LEN, 16);
    for (let f = 0; f < CLIP_LEN; f++) {
      const st = poss[f][0];
      const multi = poss[f][5];
      if (st === 'control') bctx.fillStyle = t.ctrl;
      else if (multi || st === 'multiple') bctx.fillStyle = t.multi;
      else if (st === 'restart' || st === 'boundary' || st === 'lost') bctx.fillStyle = t.dead;
      else bctx.fillStyle = t.liveOther;
      bctx.fillRect(f, 0, 1, 16);
    }
  }

  // Shoelace polygon area (m^2)
  function polygonArea(hull) {
    if (!hull || hull.length < 3) return 0;
    let sum = 0;
    for (let i = 0; i < hull.length; i++) {
      const a = hull[i];
      const b = hull[(i + 1) % hull.length];
      sum += a[0] * b[1] - b[0] * a[1];
    }
    return Math.abs(sum) * 0.5;
  }

  function median(arr) {
    if (!arr.length) return null;
    const s = arr.slice().sort((a, b) => a - b);
    const m = Math.floor(s.length / 2);
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) * 0.5;
  }

  // Lazy per-clip tactical precomputation (shapes, areas, prefix heatmaps, tracks)
  const HEAT_STEP = 25;
  const HEAT_KERNEL = [1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16];

  function smoothHeatGrid(raw, hw, hh) {
    let g = new Float32Array(raw);
    const tmp = new Float32Array(hw * hh);
    for (let pass = 0; pass < 2; pass++) {
      // Horizontal
      for (let y = 0; y < hh; y++) {
        const row = y * hw;
        for (let x = 0; x < hw; x++) {
          let acc = 0;
          for (let k = -2; k <= 2; k++) {
            const nx = x + k;
            if (nx >= 0 && nx < hw) acc += g[row + nx] * HEAT_KERNEL[k + 2];
          }
          tmp[row + x] = acc;
        }
      }
      // Vertical
      for (let y = 0; y < hh; y++) {
        const row = y * hw;
        for (let x = 0; x < hw; x++) {
          let acc = 0;
          for (let k = -2; k <= 2; k++) {
            const ny = y + k;
            if (ny >= 0 && ny < hh) acc += tmp[ny * hw + x] * HEAT_KERNEL[k + 2];
          }
          g[row + x] = acc;
        }
      }
    }
    return g;
  }

  function getClipTactics(cIdx) {
    if (tacticsCache[cIdx]) return tacticsCache[cIdx];
    const cData = clipData[cIdx];
    const hw = PREVIEW_DATA.pitch.heatW;
    const hh = PREVIEW_DATA.pitch.heatH;
    const gridLen = hw * hh;

    const shapes = [new Array(CLIP_LEN).fill(null), new Array(CLIP_LEN).fill(null)];
    const centroidDist = new Array(CLIP_LEN).fill(null);
    const deadFlags = new Uint8Array(CLIP_LEN);
    const frameCells = [new Array(CLIP_LEN), new Array(CLIP_LEN)];
    const checkpoints = [
      [new Float32Array(gridLen)],
      [new Float32Array(gridLen)]
    ];
    const running = [new Float32Array(gridLen), new Float32Array(gridLen)];
    const trackMap = new Map();

    for (let f = 0; f < CLIP_LEN; f++) {
      const possRow = cData.poss[f];
      const st = possRow[0];
      const isDead = st === 'restart' || st === 'boundary' || st === 'multiple' || Boolean(possRow[5]);
      deadFlags[f] = isDead ? 1 : 0;

      const byTeam = [[], []];
      const heatPts = [[], []];
      for (const p of cData.players[f]) {
        const [tid, tm, role, , , , , xm, ym] = p;
        if (xm === null || ym === null) continue;
        if (xm < -2 || xm > PITCH_W + 2 || ym < -2 || ym > PITCH_H + 2) continue;

        let arr = trackMap.get(tid);
        if (!arr) { arr = []; trackMap.set(tid, arr); }
        arr.push([f, xm, ym, tm]);

        if (role === 0 && (tm === 0 || tm === 1)) {
          byTeam[tm].push([xm, ym]);
          if (xm >= 0 && xm <= PITCH_W && ym >= 0 && ym <= PITCH_H) {
            const ix = Math.min(hw - 1, Math.max(0, Math.floor((xm / PITCH_W) * hw)));
            const iy = Math.min(hh - 1, Math.max(0, Math.floor((ym / PITCH_H) * hh)));
            heatPts[tm].push(iy * hw + ix);
          }
        }
      }

      for (const tm of [0, 1]) {
        // Record heatmap cells only when outfield count is 1..10 (matches tactics4 sanity cap)
        if (heatPts[tm].length >= 1 && heatPts[tm].length <= 10) {
          frameCells[tm][f] = heatPts[tm];
          for (const idx of heatPts[tm]) running[tm][idx] += 1;
        } else {
          frameCells[tm][f] = [];
        }
        if ((f + 1) % HEAT_STEP === 0) {
          checkpoints[tm].push(new Float32Array(running[tm]));
        }

        const group = byTeam[tm];
        if (!isDead && group.length >= 4 && group.length <= 10) {
          let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, sx = 0, sy = 0;
          for (const [x, y] of group) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
            sx += x; sy += y;
          }
          const hull = convexHull(group);
          shapes[tm][f] = {
            n: group.length,
            width: maxY - minY,
            depth: maxX - minX,
            hullArea: polygonArea(hull),
            cx: sx / group.length,
            cy: sy / group.length
          };
        }
      }
      if (shapes[0][f] && shapes[1][f]) {
        centroidDist[f] = Math.hypot(
          shapes[0][f].cx - shapes[1][f].cx,
          shapes[0][f].cy - shapes[1][f].cy
        );
      }
    }

    // Tracks with >= 12 located frames sorted by duration
    const tracks = {};
    const trackList = [];
    for (const [tid, pts] of trackMap.entries()) {
      if (pts.length < 12) continue;
      tracks[String(tid)] = pts;
      trackList.push({ id: String(tid), len: pts.length, team: pts[0][3] });
    }
    trackList.sort((a, b) => b.len - a.len);

    // Precompute medians for footer summary
    const medians = {
      width: [median(shapes[0].filter(Boolean).map(s => s.width)), median(shapes[1].filter(Boolean).map(s => s.width))],
      depth: [median(shapes[0].filter(Boolean).map(s => s.depth)), median(shapes[1].filter(Boolean).map(s => s.depth))],
      hull: [median(shapes[0].filter(Boolean).map(s => s.hullArea)), median(shapes[1].filter(Boolean).map(s => s.hullArea))],
      dist: median(centroidDist.filter(v => v !== null))
    };

    const cached = { shapes, centroidDist, deadFlags, frameCells, checkpoints, tracks, trackList, medians };
    tacticsCache[cIdx] = cached;
    return cached;
  }

  function populateTrackSelector(cIdx) {
    const sel = $('selTrackPath');
    const tac = getClipTactics(cIdx);
    sel.innerHTML = '<option value="">Quỹ đạo ID: Tắt</option>';
    for (const item of tac.trackList) {
      const opt = document.createElement('option');
      opt.value = item.id;
      const tmTxt = item.team === 0 ? 'Đội A' : item.team === 1 ? 'Đội B' : '?';
      opt.textContent = `Quỹ đạo #${item.id} · ${tmTxt} (${(item.len / FPS).toFixed(1)}s)`;
      sel.append(opt);
    }
    selectedTrackId = '';
    sel.value = '';
  }

  function getCumulativeRaw(tac, tm, endFrame) {
    const hw = PREVIEW_DATA.pitch.heatW;
    const hh = PREVIEW_DATA.pitch.heatH;
    const cpIdx = Math.floor((endFrame + 1) / HEAT_STEP);
    const out = new Float32Array(tac.checkpoints[tm][cpIdx]);
    const startF = cpIdx * HEAT_STEP;
    for (let f = startF; f <= endFrame; f++) {
      for (const cell of tac.frameCells[tm][f]) out[cell] += 1;
    }
    return { raw: out, hw, hh };
  }

  function computeThirdShares(raw, hw, hh) {
    let l = 0, m = 0, r = 0;
    const t1 = Math.floor(hw / 3);
    const t2 = Math.floor((hw * 2) / 3);
    for (let y = 0; y < hh; y++) {
      const row = y * hw;
      for (let x = 0; x < hw; x++) {
        const v = raw[row + x];
        if (x < t1) l += v;
        else if (x < t2) m += v;
        else r += v;
      }
    }
    const sum = l + m + r;
    if (sum <= 0) return 'Chưa có vị trí';
    return `${Math.round(l / sum * 100)}% T · ${Math.round(m / sum * 100)}% G · ${Math.round(r / sum * 100)}% P`;
  }

  // Draw clean pitch markings onto an arbitrary 2D context
  function drawPitchOnCtx(ctx, w, h, t, pad = 4, drawMarkings = true) {
    const px = x => pad + x * ((w - pad * 2) / PITCH_W);
    const py = y => pad + y * ((h - pad * 2) / PITCH_H);
    const pw = val => val * ((w - pad * 2) / PITCH_W);
    const ph = val => val * ((h - pad * 2) / PITCH_H);
    if (!drawMarkings) {
      ctx.fillStyle = t.pitchBg;
      ctx.fillRect(0, 0, w, h);
      const sw = w / 10;
      ctx.fillStyle = t.pitchStripe;
      for (let i = 0; i < 10; i += 2) ctx.fillRect(i * sw, 0, sw, h);
      return { px, py, pw, ph };
    }
    ctx.save();
    ctx.strokeStyle = t.pitchLine;
    ctx.lineWidth = t.notebook ? 1.25 : 1.15;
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

  function renderOneHeatmap(ctx, w, h, smoothed, top, rgbBase, t) {
    const mapFn = drawPitchOnCtx(ctx, w, h, t, 4, false);
    const hw = PREVIEW_DATA.pitch.heatW;
    const hh = PREVIEW_DATA.pitch.heatH;
    const data = heatImg.data;
    const hotR = 255, hotG = 250, hotB = 200;

    for (let i = 0; i < hw * hh; i++) {
      const val = smoothed[i];
      const off = i * 4;
      const q = top > 0 ? Math.sqrt(val / top) : 0;
      if (q < 0.04) {
        data[off + 3] = 0;
        continue;
      }
      // 2-stop thermal ramp: team base -> vivid amber/yellow-white hot core
      const mix = Math.max(0, (q - 0.35) / 0.65);
      data[off] = Math.round(rgbBase[0] * (1 - mix) + hotR * mix);
      data[off + 1] = Math.round(rgbBase[1] * (1 - mix) + hotG * mix);
      data[off + 2] = Math.round(rgbBase[2] * (1 - mix) + hotB * mix);
      data[off + 3] = Math.round(232 * Math.pow(q, 0.85));
    }
    heatCtx.putImageData(heatImg, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(heatCanvas, mapFn.px(0), mapFn.py(0), mapFn.pw(PITCH_W), mapFn.ph(PITCH_H));
    ctx.restore();
    // Draw crisp markings on top so lines remain legible
    drawPitchOnCtx(ctx, w, h, t, 4, true);
  }

  function renderDualHeatmaps(cIdx, f, t) {
    const targetF = heatMode === 'full' ? CLIP_LEN - 1 : f;
    const key = `${cIdx}|${currentTheme}|${heatMode}|${Math.floor(targetF / 2)}`;
    if (key === lastHeatRenderKey) return;
    lastHeatRenderKey = key;

    const tac = getClipTactics(cIdx);
    const r0 = getCumulativeRaw(tac, 0, targetF);
    const r1 = getCumulativeRaw(tac, 1, targetF);
    const s0 = smoothHeatGrid(r0.raw, r0.hw, r0.hh);
    const s1 = smoothHeatGrid(r1.raw, r1.hw, r1.hh);

    let top = 1e-6;
    for (let i = 0; i < s0.length; i++) {
      if (s0[i] > top) top = s0[i];
      if (s1[i] > top) top = s1[i];
    }
    renderOneHeatmap(heatACtx, heatACanvas.width, heatACanvas.height, s0, top, t.vorA, t);
    renderOneHeatmap(heatBCtx, heatBCanvas.width, heatBCanvas.height, s1, top, t.vorB, t);

    $('heatMetaA').textContent = computeThirdShares(r0.raw, r0.hw, r0.hh);
    $('heatMetaB').textContent = computeThirdShares(r1.raw, r1.hw, r1.hh);
  }

  // Interactive tactical time-series graph (Width / Depth / Hull Area / Centroid Dist)
  function renderTacGraph(cIdx, f) {
    const tac = getClipTactics(cIdx);
    const t = THEMES[currentTheme];
    const w = tacGraph.width;
    const h = tacGraph.height;
    const padL = 48, padR = 16, padT = 18, padB = 28;
    const gw = w - padL - padR;
    const gh = h - padT - padB;

    tgCtx.clearRect(0, 0, w, h);

    // Subtle shaded bands for dead-ball frames
    tgCtx.fillStyle = t.notebook ? 'rgba(30,53,43,0.08)' : 'rgba(139,155,145,0.16)';
    for (let i = 0; i < CLIP_LEN; i++) {
      if (tac.deadFlags[i]) {
        const x = padL + (i / (CLIP_LEN - 1)) * gw;
        tgCtx.fillRect(x, padT, gw / CLIP_LEN + 0.6, gh);
      }
    }

    let seriesList = [];
    let unit = 'm';
    let summaryTxt = '';

    if (tacMetric === 'dist') {
      seriesList = [{ values: tac.centroidDist, color: t.cyan, label: 'Cự ly 2 tâm' }];
      const med = tac.medians.dist;
      summaryTxt = med !== null
        ? `Trung vị cự ly 2 tâm clip ${clipData[cIdx].clip}: ${med.toFixed(1)} m · Bấm biểu đồ để tua video`
        : 'Thiếu khung thấy đủ cả hai đội (4–10 người/đội)';
    } else {
      const key = tacMetric === 'width' ? 'width' : tacMetric === 'depth' ? 'depth' : 'hullArea';
      unit = tacMetric === 'hull' ? 'm²' : 'm';
      const v0 = tac.shapes[0].map(s => (s ? s[key] : null));
      const v1 = tac.shapes[1].map(s => (s ? s[key] : null));
      seriesList = [
        { values: v0, color: t.teamA, label: 'Đội A' },
        { values: v1, color: t.teamB, label: 'Đội B' }
      ];
      const meds = tac.medians[tacMetric];
      const fmt = v => (v === null ? '—' : tacMetric === 'hull' ? `${Math.round(v)} m²` : `${v.toFixed(1)} m`);
      summaryTxt = `Trung vị clip ${clipData[cIdx].clip}: Đội A ${fmt(meds[0])} · Đội B ${fmt(meds[1])} · Bấm biểu đồ để tua`;
    }

    // Compute clean y-axis max
    let rawMax = 4;
    for (const s of seriesList) {
      for (const v of s.values) if (v !== null && v > rawMax) rawMax = v;
    }
    const stepBase = unit === 'm²' ? 200 : 10;
    const yMax = Math.max(stepBase, Math.ceil(rawMax / stepBase) * stepBase);

    // Horizontal gridlines & labels
    tgCtx.font = '600 10.5px Cascadia Mono, Consolas, monospace';
    tgCtx.textAlign = 'right';
    tgCtx.textBaseline = 'middle';
    const mutedCol = getComputedStyle(document.documentElement).getPropertyValue('--ink-muted').trim() || '#667';
    const softCol = getComputedStyle(document.documentElement).getPropertyValue('--border-soft').trim() || '#999';
    for (let i = 0; i <= 4; i++) {
      const y = padT + gh - (gh * i) / 4;
      tgCtx.strokeStyle = softCol;
      tgCtx.lineWidth = 1;
      tgCtx.beginPath(); tgCtx.moveTo(padL, y); tgCtx.lineTo(padL + gw, y); tgCtx.stroke();
      tgCtx.fillStyle = mutedCol;
      const valLbl = Math.round((yMax * i) / 4);
      tgCtx.fillText(i === 4 ? `${valLbl}${unit}` : `${valLbl}`, padL - 6, y);
    }

    // X-axis time ticks
    tgCtx.textAlign = 'center';
    tgCtx.textBaseline = 'top';
    for (let sec = 0; sec <= 30; sec += 5) {
      const x = padL + (sec / 30) * gw;
      tgCtx.fillStyle = mutedCol;
      tgCtx.fillText(`${sec}s`, x, padT + gh + 7);
    }

    // Plot curves
    for (const s of seriesList) {
      tgCtx.save();
      tgCtx.strokeStyle = s.color;
      tgCtx.lineWidth = 2;
      tgCtx.beginPath();
      let started = false;
      for (let i = 0; i < CLIP_LEN; i++) {
        const v = s.values[i];
        if (v === null) { started = false; continue; }
        const x = padL + (i / (CLIP_LEN - 1)) * gw;
        const y = padT + gh - (v / yMax) * gh;
        if (!started) { tgCtx.moveTo(x, y); started = true; }
        else tgCtx.lineTo(x, y);
      }
      tgCtx.stroke();
      tgCtx.restore();
    }

    // Playhead line + live value dots
    const px = padL + (f / (CLIP_LEN - 1)) * gw;
    tgCtx.strokeStyle = t.ball;
    tgCtx.lineWidth = 2;
    tgCtx.beginPath(); tgCtx.moveTo(px, padT); tgCtx.lineTo(px, padT + gh); tgCtx.stroke();
    for (const s of seriesList) {
      const v = s.values[f];
      if (v === null) continue;
      const py = padT + gh - (v / yMax) * gh;
      tgCtx.fillStyle = s.color;
      tgCtx.strokeStyle = t.outline;
      tgCtx.lineWidth = 1.5;
      tgCtx.beginPath(); tgCtx.arc(px, py, 4.2, 0, Math.PI * 2); tgCtx.fill(); tgCtx.stroke();
    }

    $('tacGraphSummary').textContent = summaryTxt;
  }

  // Render Waffle 10x10 + Rotated Stat
  function renderWaffle(cIdx) {
    const st = clipData[cIdx].stats;
    const total = st.frames;
    let solidPct, hatchPct, labelSolid, labelHatch, labelEmpty, bigVal, bigCap, figText;

    if (waffleMode === 'ball') {
      solidPct = Math.round(st.detected / total * 100);
      hatchPct = Math.round(st.interpolated / total * 100);
      const emptyPct = Math.max(0, 100 - solidPct - hatchPct);
      const cov = ((st.detected + st.interpolated) / total * 100).toFixed(1);
      figText = 'FIG. 03 · BALL COVERAGE LATTICE';
      bigVal = cov + '%';
      bigCap = `độ phủ bóng clip ${clipData[cIdx].clip}`;
      labelSolid = `Phát hiện ${solidPct}% (${st.detected})`;
      labelHatch = `Nội suy ${hatchPct}% (${st.interpolated})`;
      labelEmpty = `Mất dấu ${emptyPct}% (${st.lost})`;
    } else {
      solidPct = Math.round(st.control / total * 100);
      hatchPct = Math.round(st.live_other / total * 100);
      const emptyPct = Math.max(0, 100 - solidPct - hatchPct);
      figText = 'FIG. 03 · POSSESSION V3 LATTICE';
      bigVal = (st.control / total * 100).toFixed(1) + '%';
      bigCap = `control rõ · clip ${clipData[cIdx].clip}`;
      labelSolid = `Control ${solidPct}% (${st.control})`;
      labelHatch = `Live khác ${hatchPct}% (${st.live_other})`;
      labelEmpty = `Bóng chết/mất ${emptyPct}% (${st.dead})`;
    }

    $('waffleFig').textContent = figText;
    $('rotatedStat').textContent = bigVal;
    $('rotatedCaption').textContent = bigCap;

    for (let i = 0; i < 100; i++) {
      const c = waffleCells[i];
      if (i < solidPct) c.className = 'w-cell solid';
      else if (i < solidPct + hatchPct) c.className = 'w-cell hatched';
      else c.className = 'w-cell empty';
    }
    $('waffleLegend').innerHTML =
      `<span class="wl-item"><i class="wl-box solid"></i>${labelSolid}</span>` +
      `<span class="wl-item"><i class="wl-box hatched"></i>${labelHatch}</span>` +
      `<span class="wl-item"><i class="wl-box empty"></i>${labelEmpty}</span>`;
  }

  // Render Editorial Section (Waffle, Vertical Bars, Event Log)
  function renderEditorial(cIdx) {
    const c = clipData[cIdx];
    const st = c.stats;
    renderWaffle(cIdx);

    const pCtrl = Math.round(st.control / st.frames * 100);
    const pLive = Math.round(st.live_other / st.frames * 100);
    const pDead = Math.max(0, 100 - pCtrl - pLive);

    $('vbarPct1').textContent = pCtrl + '%';
    $('vbarPct2').textContent = pLive + '%';
    $('vbarPct3').textContent = pDead + '%';
    $('vbar1').style.height = Math.max(24, Math.min(100, pCtrl + 16)) + '%';
    $('vbar2').style.height = Math.max(24, Math.min(100, pLive + 16)) + '%';
    $('vbar3').style.height = Math.max(24, Math.min(100, pDead + 16)) + '%';
    $('clipFrameTotal').textContent = `${st.frames} KHUNG · HOMO ${st.homography_frames}`;

    const tot = PREVIEW_DATA.totals;
    const totCov = ((tot.detected + tot.interpolated) / tot.frames * 100).toFixed(2);
    $('globalSummary').textContent =
      `Toàn bộ 7 clip: phủ bóng ${totCov}% (${tot.detected} + ${tot.interpolated}/${tot.frames}) · control ${tot.control} khung · ${tot.passes} ứng viên chuyền`;

    // Defend side indicators
    $('sideA').textContent = c.defendSide['0'] === 0 ? '← Nhà (x=0)' : 'Nhà (x=105) →';
    $('sideB').textContent = c.defendSide['1'] === 0 ? '← Nhà (x=0)' : 'Nhà (x=105) →';

    // Event log
    const evList = $('eventList');
    evList.innerHTML = '';
    $('eventCount').textContent = `${c.events.length} MỐC`;
    if (!c.events.length) {
      evList.innerHTML = '<div style="font-size:12px;color:var(--ink-muted)">Không có sự kiện cảnh báo hoặc ứng viên chuyền nào.</div>';
    } else {
      c.events.forEach(ev => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'ev-item';
        const sec = (ev.start / FPS).toFixed(2).padStart(5, '0');
        const tagText = ev.type === 'pass' ? 'PASS' : ev.type === 'multiple' ? 'MULTI' : ev.type === 'restart' ? 'DEAD' : 'OUT';
        btn.innerHTML =
          `<span class="ev-time">${sec}s</span>` +
          `<span class="ev-tag ${ev.type}">${tagText}</span>` +
          `<span class="ev-label">${ev.label}</span>`;
        btn.onclick = () => jumpToGlobalFrame(cIdx * CLIP_LEN + Math.max(0, ev.start - 15), true);
        evList.append(btn);
      });
    }
  }

  // Draw crisp FIFA pitch markings on minimap
  function drawPitch(t) {
    mctx.fillStyle = t.pitchBg;
    mctx.fillRect(0, 0, MM_W, MM_H);

    // Mowed grass stripes (or subtle vertical grid for notebook)
    const stripes = 12;
    const sw = MM_W / stripes;
    mctx.fillStyle = t.pitchStripe;
    for (let i = 0; i < stripes; i += 2) {
      mctx.fillRect(i * sw, 0, sw, MM_H);
    }

    if (t.ledGrid) {
      mctx.strokeStyle = 'rgba(255,184,0,0.08)';
      mctx.lineWidth = 1;
      for (let x = 0; x <= MM_W; x += 25) { mctx.beginPath(); mctx.moveTo(x, 0); mctx.lineTo(x, MM_H); mctx.stroke(); }
      for (let y = 0; y <= MM_H; y += 25) { mctx.beginPath(); mctx.moveTo(0, y); mctx.lineTo(MM_W, y); mctx.stroke(); }
    }

    // Outer boundary & markings
    mctx.save();
    mctx.strokeStyle = t.pitchLine;
    mctx.lineWidth = t.notebook ? 1.6 : 1.5;
    const pad = 4;
    const px = x => pad + x * ((MM_W - pad * 2) / PITCH_W);
    const py = y => pad + y * ((MM_H - pad * 2) / PITCH_H);
    const pw = w => w * ((MM_W - pad * 2) / PITCH_W);
    const ph = h => h * ((MM_H - pad * 2) / PITCH_H);

    mctx.strokeRect(px(0), py(0), pw(PITCH_W), ph(PITCH_H));
    // Halfway line
    mctx.beginPath(); mctx.moveTo(px(PITCH_W / 2), py(0)); mctx.lineTo(px(PITCH_W / 2), py(PITCH_H)); mctx.stroke();
    // Center circle & spot
    mctx.beginPath(); mctx.arc(px(PITCH_W / 2), py(PITCH_H / 2), pw(9.15), 0, Math.PI * 2); mctx.stroke();
    mctx.fillStyle = t.pitchLine;
    mctx.beginPath(); mctx.arc(px(PITCH_W / 2), py(PITCH_H / 2), 2.5, 0, Math.PI * 2); mctx.fill();
    // Penalty boxes (16.5m x 40.32m)
    mctx.strokeRect(px(0), py((PITCH_H - 40.32) / 2), pw(16.5), ph(40.32));
    mctx.strokeRect(px(PITCH_W - 16.5), py((PITCH_H - 40.32) / 2), pw(16.5), ph(40.32));
    // 6-yard boxes (5.5m x 18.32m)
    mctx.strokeRect(px(0), py((PITCH_H - 18.32) / 2), pw(5.5), ph(18.32));
    mctx.strokeRect(px(PITCH_W - 5.5), py((PITCH_H - 18.32) / 2), pw(5.5), ph(18.32));
    // Penalty spots & arcs
    mctx.beginPath(); mctx.arc(px(11), py(PITCH_H / 2), 2, 0, Math.PI * 2); mctx.fill();
    mctx.beginPath(); mctx.arc(px(PITCH_W - 11), py(PITCH_H / 2), 2, 0, Math.PI * 2); mctx.fill();
    mctx.beginPath(); mctx.arc(px(11), py(PITCH_H / 2), pw(9.15), -0.92, 0.92); mctx.stroke();
    mctx.beginPath(); mctx.arc(px(PITCH_W - 11), py(PITCH_H / 2), pw(9.15), Math.PI - 0.92, Math.PI + 0.92); mctx.stroke();
    mctx.restore();

    return { px, py, pw, ph };
  }

  // Trace camera FoV polygon path in minimap coordinates
  function traceFovPath(fovPoly, mapFn) {
    mctx.beginPath();
    fovPoly.forEach(([fx, fy], idx) => {
      const sx = mapFn.px(fx);
      const sy = mapFn.py(fy);
      if (idx === 0) mctx.moveTo(sx, sy);
      else mctx.lineTo(sx, sy);
    });
    mctx.closePath();
  }

  // Draw shaded exterior outside visible camera FoV cone
  function drawFovCone(fovPoly, t, mapFn) {
    if (!fovPoly || fovPoly.length < 3) return;
    mctx.save();
    mctx.beginPath();
    mctx.rect(mapFn.px(0), mapFn.py(0), mapFn.pw(PITCH_W), mapFn.ph(PITCH_H));
    fovPoly.forEach(([fx, fy], idx) => {
      const sx = mapFn.px(fx);
      const sy = mapFn.py(fy);
      if (idx === 0) mctx.moveTo(sx, sy);
      else mctx.lineTo(sx, sy);
    });
    mctx.closePath();
    mctx.fillStyle = t.notebook ? 'rgba(30, 53, 43, 0.10)' : 'rgba(4, 12, 8, 0.36)';
    mctx.fill('evenodd');

    traceFovPath(fovPoly, mapFn);
    mctx.strokeStyle = t.notebook ? 'rgba(30, 53, 43, 0.48)' : 'rgba(255, 255, 255, 0.58)';
    mctx.lineWidth = 1.25;
    mctx.setLineDash([5, 4]);
    mctx.stroke();
    mctx.restore();
  }

  // Draw high-res, radius-bounded, FoV-clipped Voronoi Space Control with crisp contour
  function drawVoronoi(outfield, fovPoly, t, mapFn) {
    if (outfield.length < 4) return;
    const hasA = outfield.some(p => p.team === 0);
    const hasB = outfield.some(p => p.team === 1);
    if (!hasA || !hasB) return;

    const data = vorImg.data;
    const colA = t.vorA;
    const colB = t.vorB;
    const alpha = t.voronoiAlpha;
    const stepX = PITCH_W / VOR_W;
    const stepY = PITCH_H / VOR_H;
    let idx = 0;
    let wIdx = 0;

    for (let y = 0; y < VOR_H; y++) {
      const py = (y + 0.5) * stepY;
      for (let x = 0; x < VOR_W; x++) {
        const px = (x + 0.5) * stepX;
        let bestD = Infinity;
        let bestTeam = -1;
        for (let i = 0; i < outfield.length; i++) {
          const p = outfield[i];
          const dx = px - p.xm;
          const dy = py - p.ym;
          const d = dx * dx + dy * dy;
          if (d < bestD) { bestD = d; bestTeam = p.team; }
        }
        if (bestTeam < 0 || bestD > VOR_MAX_R2) {
          vorWinners[wIdx++] = -1;
          data[idx++] = 0;
          data[idx++] = 0;
          data[idx++] = 0;
          data[idx++] = 0;
          continue;
        }
        vorWinners[wIdx++] = bestTeam;
        const rgb = bestTeam === 0 ? colA : colB;
        const falloff = 1.0 - 0.52 * (Math.sqrt(bestD) / VOR_MAX_R);
        const hatchKeep = !t.hatchedVoronoi || ((x + y) % 5 < 2);
        data[idx++] = rgb[0];
        data[idx++] = rgb[1];
        data[idx++] = rgb[2];
        data[idx++] = hatchKeep ? Math.round(alpha * falloff) : 10;
      }
    }

    // Crisp contour line between Team A and Team B regions
    const cRgb = t.vorContour;
    for (let y = 1; y < VOR_H; y++) {
      const row = y * VOR_W;
      for (let x = 1; x < VOR_W; x++) {
        const wi = row + x;
        const w = vorWinners[wi];
        if (w < 0) continue;
        const wl = vorWinners[wi - 1];
        const wu = vorWinners[wi - VOR_W];
        if ((wl >= 0 && wl !== w) || (wu >= 0 && wu !== w)) {
          const off = wi * 4;
          data[off] = cRgb[0];
          data[off + 1] = cRgb[1];
          data[off + 2] = cRgb[2];
          data[off + 3] = cRgb[3];
        }
      }
    }

    vorCtx.putImageData(vorImg, 0, 0);
    mctx.save();
    if (fovPoly && fovPoly.length >= 3) {
      traceFovPath(fovPoly, mapFn);
      mctx.clip();
    }
    if (t.vorNeutral) {
      mctx.fillStyle = t.vorNeutral;
      mctx.fillRect(mapFn.px(0), mapFn.py(0), mapFn.pw(PITCH_W), mapFn.ph(PITCH_H));
    }
    mctx.imageSmoothingEnabled = !t.hatchedVoronoi;
    mctx.drawImage(vorCanvas, mapFn.px(0), mapFn.py(0), mapFn.pw(PITCH_W), mapFn.ph(PITCH_H));
    mctx.restore();
  }

  // Draw precomputed Heatmap overlay for current clip
  function drawHeatmap(cData, t, mapFn) {
    const hw = PREVIEW_DATA.pitch.heatW;
    const hh = PREVIEW_DATA.pitch.heatH;
    const g0 = cData.heatmap['0'];
    const g1 = cData.heatmap['1'];
    const c0 = t.teamARgba;
    const c1 = t.teamBRgba;
    const data = heatImg.data;
    for (let i = 0; i < hw * hh; i++) {
      const v0 = g0[i] || 0;
      const v1 = g1[i] || 0;
      const off = i * 4;
      if (v0 === 0 && v1 === 0) {
        data[off + 3] = 0;
        continue;
      }
      if (v0 >= v1) {
        data[off] = c0[0]; data[off + 1] = c0[1]; data[off + 2] = c0[2];
        data[off + 3] = Math.round(v0 * 0.58);
      } else {
        data[off] = c1[0]; data[off + 1] = c1[1]; data[off + 2] = c1[2];
        data[off + 3] = Math.round(v1 * 0.58);
      }
    }
    heatCtx.putImageData(heatImg, 0, 0);
    mctx.save();
    mctx.imageSmoothingEnabled = true;
    mctx.drawImage(heatCanvas, mapFn.px(0), mapFn.py(0), mapFn.pw(PITCH_W), mapFn.ph(PITCH_H));
    mctx.restore();
  }

  // Draw Team Shape convex hull + Defensive Line + players + ball
  function drawMinimap(cData, f, holderId, possRow, t) {
    const mapFn = drawPitch(t);
    const framePlayers = cData.players[f];
    const validAll = [];
    const outfield = [];
    let countA = 0;
    let countB = 0;

    for (const p of framePlayers) {
      const [tid, tm, role, , , , , xm, ym] = p;
      if (tm === 0) countA++;
      else if (tm === 1) countB++;
      if (xm === null || ym === null) continue;
      if (xm < -2 || xm > PITCH_W + 2 || ym < -2 || ym > PITCH_H + 2) continue;
      const obj = { id: tid, team: tm, role, xm, ym };
      validAll.push(obj);
      if (role === 0 && (tm === 0 || tm === 1)) outfield.push(obj);
    }

    $('sbTeamA').textContent = String(countA);
    $('sbTeamB').textContent = String(countB);

    const state = possRow[0];
    const isDeadBall = state === 'restart' || state === 'boundary' || state === 'multiple' || Boolean(possRow[5]);
    const fovPoly = (cData.fov && cData.fov[f]) ? cData.fov[f] : [];

    const hasHomo = validAll.length > 0;
    if (isDeadBall) {
      $('homoStatus').textContent = `Bóng chết (${state.toUpperCase()}) · Tạm ẩn Voronoi/Shape`;
    } else {
      $('homoStatus').textContent = hasHomo ? `Homography OK (${validAll.length} người)` : 'Ẩn (thiếu homography)';
    }

    if (layers.heatmap) drawHeatmap(cData, t, mapFn);
    if (layers.voronoi && hasHomo && !isDeadBall) drawVoronoi(outfield, fovPoly, t, mapFn);
    if (layers.fov && fovPoly.length >= 3) drawFovCone(fovPoly, t, mapFn);

    // Per-team Team Shape, Defensive Line & Live Tactical Table
    const tac = getClipTactics(currentClipIdx);
    const updateTeamRow = (tm, suf) => {
      const group = outfield.filter(p => p.team === tm);
      const s = tac.shapes[tm][f];
      $('n' + suf).textContent = String(group.length);
      if (isDeadBall || !s) {
        $('w' + suf).textContent = '—';
        $('d' + suf).textContent = '—';
        $('h' + suf).textContent = '—';
        $('c' + suf).textContent = '—';
        return;
      }
      $('w' + suf).textContent = `${s.width.toFixed(1)}m`;
      $('d' + suf).textContent = `${s.depth.toFixed(1)}m`;
      $('h' + suf).textContent = `${Math.round(s.hullArea)}m²`;
      $('c' + suf).textContent = `${s.cx.toFixed(0)}, ${s.cy.toFixed(0)}`;

      const xs = group.map(p => p.xm);
      const ys = group.map(p => p.ym);
      const minX = Math.min(...xs), maxX = Math.max(...xs);
      const minY = Math.min(...ys), maxY = Math.max(...ys);
      const col = tm === 0 ? t.teamA : t.teamB;
      const rgb = tm === 0 ? t.teamARgba : t.teamBRgba;

      if (layers.shape) {
        const hull = convexHull(group.map(p => [p.xm, p.ym]));
        mctx.save();
        mctx.beginPath();
        hull.forEach(([hx, hy], idx) => {
          const sx = mapFn.px(hx), sy = mapFn.py(hy);
          if (idx === 0) mctx.moveTo(sx, sy); else mctx.lineTo(sx, sy);
        });
        mctx.closePath();
        mctx.fillStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},0.16)`;
        mctx.fill();
        mctx.strokeStyle = col;
        mctx.lineWidth = 1.6;
        if (t.notebook) mctx.setLineDash([4, 3]);
        mctx.stroke();
        // Centroid cross
        mctx.setLineDash([]);
        const scx = mapFn.px(s.cx), scy = mapFn.py(s.cy);
        mctx.beginPath();
        mctx.moveTo(scx - 5, scy); mctx.lineTo(scx + 5, scy);
        mctx.moveTo(scx, scy - 5); mctx.lineTo(scx, scy + 5);
        mctx.stroke();
        mctx.restore();
      }

      if (layers.defline) {
        const defSide = cData.defendSide[String(tm)];
        const lineX = defSide === 0 ? minX : maxX;
        const slx = mapFn.px(lineX);
        const y0 = Math.max(1.5, minY - 2.5);
        const y1 = Math.min(PITCH_H - 1.5, maxY + 2.5);
        const sy0 = mapFn.py(y0);
        const sy1 = mapFn.py(y1);
        mctx.save();
        mctx.strokeStyle = col;
        mctx.lineWidth = 2;
        mctx.setLineDash([6, 4]);
        mctx.beginPath();
        mctx.moveTo(slx, sy0);
        mctx.lineTo(slx, sy1);
        mctx.stroke();
        // End-cap ticks showing bounded lateral span
        mctx.setLineDash([]);
        mctx.beginPath();
        mctx.moveTo(slx - 4, sy0); mctx.lineTo(slx + 4, sy0);
        mctx.moveTo(slx - 4, sy1); mctx.lineTo(slx + 4, sy1);
        mctx.stroke();
        mctx.restore();
      }
    };

    updateTeamRow(0, 'A');
    updateTeamRow(1, 'B');

    // Inter-team centroid connector & strip readout
    const cDist = tac.centroidDist[f];
    if (!isDeadBall && cDist !== null) {
      $('centroidDist').textContent = `${cDist.toFixed(1)} m`;
      if (layers.shape) {
        const s0 = tac.shapes[0][f], s1 = tac.shapes[1][f];
        const x0 = mapFn.px(s0.cx), y0 = mapFn.py(s0.cy);
        const x1 = mapFn.px(s1.cx), y1 = mapFn.py(s1.cy);
        mctx.save();
        mctx.strokeStyle = t.ballBright;
        mctx.lineWidth = 1.6;
        mctx.setLineDash([3, 3]);
        mctx.beginPath(); mctx.moveTo(x0, y0); mctx.lineTo(x1, y1); mctx.stroke();
        mctx.setLineDash([]);
        const mx = (x0 + x1) * 0.5, my = (y0 + y1) * 0.5;
        const lbl = `${cDist.toFixed(1)}m`;
        mctx.font = '700 10px Cascadia Mono, Consolas, monospace';
        const lw = mctx.measureText(lbl).width + 8;
        mctx.fillStyle = 'rgba(10,16,12,0.82)';
        mctx.fillRect(mx - lw / 2, my - 8, lw, 15);
        mctx.fillStyle = t.ballBright;
        mctx.textAlign = 'center';
        mctx.textBaseline = 'middle';
        mctx.fillText(lbl, mx, my);
        mctx.restore();
      }
    } else {
      $('centroidDist').textContent = '—';
    }

    // Ball third zone readout
    const zbx = possRow[3], zby = possRow[4];
    if (zbx === null || zby === null || zbx < 0 || zbx > PITCH_W || zby < 0 || zby > PITCH_H) {
      $('ballZone').textContent = 'Ngoài biên / thiếu tọa độ';
    } else if (zbx < 35) {
      $('ballZone').textContent = `1/3 Trái (${zbx.toFixed(1)}m)`;
    } else if (zbx < 70) {
      $('ballZone').textContent = `1/3 Giữa (${zbx.toFixed(1)}m)`;
    } else {
      $('ballZone').textContent = `1/3 Phải (${zbx.toFixed(1)}m)`;
    }

    // Selected 30s player trajectory on minimap
    if (selectedTrackId && tac.tracks[selectedTrackId]) {
      const pts = tac.tracks[selectedTrackId];
      const trCol = pts[0][3] === 0 ? t.teamA : pts[0][3] === 1 ? t.teamB : t.ballBright;
      mctx.save();
      mctx.strokeStyle = trCol;
      mctx.lineWidth = 2;
      mctx.globalAlpha = 0.85;
      mctx.beginPath();
      for (let i = 0; i < pts.length; i++) {
        const [pf, pxm, pym] = pts[i];
        const sx = mapFn.px(pxm), sy = mapFn.py(pym);
        if (i === 0 || pf - pts[i - 1][0] > 3) mctx.moveTo(sx, sy);
        else mctx.lineTo(sx, sy);
      }
      mctx.stroke();
      const curPt = pts.find(pt => pt[0] === f);
      if (curPt) {
        mctx.globalAlpha = 1;
        mctx.beginPath();
        mctx.arc(mapFn.px(curPt[1]), mapFn.py(curPt[2]), 8, 0, Math.PI * 2);
        mctx.strokeStyle = '#FFFFFF';
        mctx.lineWidth = 2.4;
        mctx.stroke();
      }
      mctx.restore();
    }

    // Interactive 2-player distance line on minimap
    if (distIds.length === 1) {
      const p1 = validAll.find(p => p.id === distIds[0]);
      if (p1) {
        mctx.save();
        mctx.beginPath();
        mctx.arc(mapFn.px(p1.xm), mapFn.py(p1.ym), 11, 0, Math.PI * 2);
        mctx.strokeStyle = '#FFFFFF';
        mctx.lineWidth = 2;
        mctx.setLineDash([4, 3]);
        mctx.stroke();
        mctx.restore();
      }
    } else if (distIds.length === 2) {
      const p1 = validAll.find(p => p.id === distIds[0]);
      const p2 = validAll.find(p => p.id === distIds[1]);
      if (p1 && p2) {
        const dm = Math.hypot(p1.xm - p2.xm, p1.ym - p2.ym);
        const x1 = mapFn.px(p1.xm), y1 = mapFn.py(p1.ym);
        const x2 = mapFn.px(p2.xm), y2 = mapFn.py(p2.ym);
        mctx.save();
        mctx.strokeStyle = '#FFFFFF';
        mctx.lineWidth = 3.2;
        mctx.beginPath(); mctx.moveTo(x1, y1); mctx.lineTo(x2, y2); mctx.stroke();
        mctx.strokeStyle = t.ballBright;
        mctx.lineWidth = 2;
        mctx.setLineDash([5, 4]);
        mctx.beginPath(); mctx.moveTo(x1, y1); mctx.lineTo(x2, y2); mctx.stroke();
        mctx.setLineDash([]);
        const mx = (x1 + x2) * 0.5, my = (y1 + y2) * 0.5;
        const lbl = `#${p1.id}↔#${p2.id}: ${dm.toFixed(1)}m`;
        mctx.font = '700 10.5px Cascadia Mono, Consolas, monospace';
        const lw = mctx.measureText(lbl).width + 10;
        mctx.fillStyle = 'rgba(10,16,12,0.9)';
        mctx.fillRect(mx - lw / 2, my - 9, lw, 17);
        mctx.strokeStyle = t.ballBright;
        mctx.lineWidth = 1.2;
        mctx.strokeRect(mx - lw / 2, my - 9, lw, 17);
        mctx.fillStyle = '#FFFFFF';
        mctx.textAlign = 'center';
        mctx.textBaseline = 'middle';
        mctx.fillText(lbl, mx, my);
        mctx.restore();
        updateDistButton(`× Xóa đo (#${p1.id} ↔ #${p2.id}: ${dm.toFixed(1)}m)`, true);
      } else {
        updateDistButton(`× Xóa đo (#${distIds[0]} ↔ #${distIds[1]}: khuất khung)`, true);
      }
    }

    // Active pass lines on minimap
    if (layers.passes) {
      for (const p of cData.passes) {
        const [fs, fe, , , ft, , , , , , sxm, sym, exm, eym, same] = p;
        if (f < fs || f > fe + 35) continue;
        if (sxm === null || sym === null || exm === null || eym === null) continue;
        const fade = f <= fe ? 1 : Math.max(0.15, 1 - (f - fe) / 35);
        mctx.save();
        mctx.globalAlpha = fade;
        mctx.strokeStyle = same ? (ft === 0 ? t.teamA : t.teamB) : t.multi;
        mctx.lineWidth = 2.2;
        if (!same) mctx.setLineDash([4, 3]);
        mctx.beginPath();
        mctx.moveTo(mapFn.px(sxm), mapFn.py(sym));
        mctx.lineTo(mapFn.px(exm), mapFn.py(eym));
        mctx.stroke();
        mctx.restore();
      }
    }

    // Player dots
    for (const p of validAll) {
      const sx = mapFn.px(p.xm), sy = mapFn.py(p.ym);
      const isHolder = holderId !== -1 && p.id === holderId;
      const col = p.team === 0 ? t.teamA : p.team === 1 ? t.teamB : t.dead;
      mctx.save();
      if (isHolder) {
        mctx.beginPath();
        mctx.arc(sx, sy, 9.5, 0, Math.PI * 2);
        mctx.strokeStyle = t.ballBright;
        mctx.lineWidth = 2.5;
        mctx.stroke();
      }
      mctx.beginPath();
      mctx.arc(sx, sy, p.role === 1 ? 5.2 : 4.8, 0, Math.PI * 2);
      mctx.fillStyle = col;
      mctx.fill();
      mctx.lineWidth = p.role === 1 ? 2 : 1.2;
      mctx.strokeStyle = p.role === 1 ? t.ballBright : t.outline;
      mctx.stroke();
      mctx.restore();
    }

    // Ball dot on minimap
    const bxm = possRow[3], bym = possRow[4];
    if (bxm !== null && bym !== null && bxm >= 0 && bxm <= PITCH_W && bym >= 0 && bym <= PITCH_H) {
      const bx = mapFn.px(bxm), by = mapFn.py(bym);
      mctx.save();
      mctx.beginPath();
      mctx.arc(bx, by, 5, 0, Math.PI * 2);
      mctx.fillStyle = possRow[5] ? t.multi : t.ballBright;
      mctx.fill();
      mctx.strokeStyle = t.outline;
      mctx.lineWidth = 1.6;
      mctx.stroke();
      mctx.restore();
    }

    // Current frame playhead on barcode
    renderBarcode(currentClipIdx);
    bctx.fillStyle = '#FFFFFF';
    bctx.fillRect(Math.max(0, f - 1), 0, 2, 16);
  }

  // Standard 105×68m pitch markings subdivided for clean w > 0 clipping
  const OFFLINE_PITCH_LINES = (() => {
    const segs = [];
    const pushLine = (x1, y1, x2, y2, n = 24) => {
      const pts = [];
      for (let i = 0; i <= n; i++) {
        const u = i / n;
        pts.push([x1 + (x2 - x1) * u, y1 + (y2 - y1) * u]);
      }
      segs.push(pts);
    };
    const pushBox = (x, y, w, h, n = 24) => {
      pushLine(x, y, x + w, y, n);
      pushLine(x + w, y, x + w, y + h, n);
      pushLine(x + w, y + h, x, y + h, n);
      pushLine(x, y + h, x, y, n);
    };
    const pushArc = (cx, cy, r, a0, a1, n = 48) => {
      const pts = [];
      for (let i = 0; i <= n; i++) {
        const a = a0 + (a1 - a0) * (i / n);
        pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]);
      }
      segs.push(pts);
    };
    pushBox(0, 0, 105, 68, 24);
    pushLine(52.5, 0, 52.5, 68, 24);
    pushArc(52.5, 34, 9.15, 0, Math.PI * 2, 48);
    // Left penalty & goal area + arc
    pushBox(0, 13.84, 16.5, 40.32, 16);
    pushBox(0, 24.84, 5.5, 18.32, 12);
    pushArc(11, 34, 9.15, -0.925, 0.925, 24);
    // Right penalty & goal area + arc
    pushBox(88.5, 13.84, 16.5, 40.32, 16);
    pushBox(99.5, 24.84, 5.5, 18.32, 12);
    pushArc(94, 34, 9.15, Math.PI - 0.925, Math.PI + 0.925, 24);
    return segs;
  })();

  function drawOfflinePitchLines(ctx, H) {
    ctx.save();
    ctx.strokeStyle = 'rgba(0, 230, 118, 0.72)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (const seg of OFFLINE_PITCH_LINES) {
      let prevOk = false;
      let px = 0, py = 0;
      for (let i = 0; i < seg.length; i++) {
        const xm = seg[i][0];
        const ym = seg[i][1];
        const w = H[6] * xm + H[7] * ym + H[8];
        if (w <= 0.05) {
          prevOk = false;
          continue;
        }
        const sx = (H[0] * xm + H[1] * ym + H[2]) / w;
        const sy = (H[3] * xm + H[4] * ym + H[5]) / w;
        const ok = Number.isFinite(sx) && Number.isFinite(sy) && sx >= -400 && sx <= 1680 && sy >= -400 && sy <= 1120;
        if (ok && prevOk) {
          ctx.moveTo(px, py);
          ctx.lineTo(sx, sy);
        }
        prevOk = ok;
        px = sx;
        py = sy;
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  // Draw main video canvas overlay (1280x720)
  function drawOverlay(cData, f, holderId, possRow, t) {
    octx.clearRect(0, 0, VW, VH);
    const framePlayers = cData.players[f];
    const [state, , holderTeam, , , multi] = possRow;
    const isControl = state === 'control' && holderId !== -1;

    // 0. Reprojected pitch lines check (Check H, clipped at w > 0)
    if (layers.pitchlines && typeof OFFLINE_PITCH_H !== 'undefined') {
      const clipH = OFFLINE_PITCH_H[String(cData.clip)];
      if (clipH && clipH[f]) drawOfflinePitchLines(octx, clipH[f]);
    }

    // 1. All players subtle foot rings
    if (layers.players) {
      for (const p of framePlayers) {
        const [tid, tm, role, x1, , x2, y2] = p;
        if (isControl && tid === holderId) continue;
        const cx = (x1 + x2) * 0.5;
        const rw = Math.max(12, Math.min(28, (x2 - x1) * 0.58));
        const rh = Math.max(5, rw * 0.36);
        const col = tm === 0 ? t.teamA : tm === 1 ? t.teamB : t.dead;
        octx.save();
        octx.beginPath();
        octx.ellipse(cx, y2, rw, rh, 0, 0, Math.PI * 2);
        octx.strokeStyle = col;
        octx.lineWidth = role === 1 ? 2.4 : 1.7;
        octx.globalAlpha = role === 1 ? 0.92 : 0.72;
        if (role === 1 || tm === -1) octx.setLineDash([4, 3]);
        octx.stroke();
        octx.fillStyle = 'rgba(10,16,12,0.72)';
        octx.font = '700 10px Cascadia Mono, Consolas, monospace';
        octx.textAlign = 'center';
        const tag = role === 1 ? `GK ${tid}` : `${tid}`;
        const tw = octx.measureText(tag).width + 6;
        octx.fillRect(cx - tw / 2, y2 + rh + 2, tw, 13);
        octx.fillStyle = '#FFFFFF';
        octx.fillText(tag, cx, y2 + rh + 12);
        octx.restore();
      }
    }

    // 2. Conservative Pass Lines
    if (layers.passes) {
      for (const p of cData.passes) {
        const [fs, fe, fromId, toId, ft, , sx, sy, ex, ey, , , , , same] = p;
        if (f < fs || f > fe + 35) continue;
        const prog = fe === fs ? 1 : Math.min(1, (f - fs) / (fe - fs));
        const fade = f <= fe ? 1 : Math.max(0.18, 1 - (f - fe) / 35);
        const cx = sx + (ex - sx) * prog;
        const cy = sy + (ey - sy) * prog;
        const col = same ? (ft === 0 ? t.teamA : t.teamB) : t.multi;
        const ang = Math.atan2(ey - sy, ex - sx);

        octx.save();
        octx.globalAlpha = fade;
        octx.strokeStyle = t.outline;
        octx.lineWidth = 5;
        octx.beginPath(); octx.moveTo(sx, sy); octx.lineTo(cx, cy); octx.stroke();

        octx.strokeStyle = col;
        octx.lineWidth = 3;
        if (!same) octx.setLineDash([8, 6]);
        octx.beginPath(); octx.moveTo(sx, sy); octx.lineTo(cx, cy); octx.stroke();
        octx.setLineDash([]);

        // Arrowhead
        octx.fillStyle = col;
        octx.beginPath();
        octx.moveTo(cx, cy);
        octx.lineTo(cx - 12 * Math.cos(ang - 0.42), cy - 12 * Math.sin(ang - 0.42));
        octx.lineTo(cx - 12 * Math.cos(ang + 0.42), cy - 12 * Math.sin(ang + 0.42));
        octx.closePath();
        octx.fill();

        // Compact label
        const mx = (sx + ex) * 0.5, my = (sy + ey) * 0.5 - 12;
        const label = `#${fromId} → #${toId}` + (same ? '' : ' !');
        octx.font = '700 12px Cascadia Mono, Consolas, monospace';
        const lw = octx.measureText(label).width + 12;
        octx.fillStyle = 'rgba(10,16,12,0.85)';
        octx.fillRect(mx - lw / 2, my - 11, lw, 18);
        octx.strokeStyle = col;
        octx.lineWidth = 1.5;
        octx.strokeRect(mx - lw / 2, my - 11, lw, 18);
        octx.fillStyle = '#FFFFFF';
        octx.textAlign = 'center';
        octx.fillText(label, mx, my + 2);
        octx.restore();
      }
    }

    // 3. Player Spotlight + camera-compensated running trail (ONLY when state === 'control')
    if (layers.spotlight && isControl) {
      const hp = framePlayers.find(p => p[0] === holderId);
      if (hp) {
        const [, tm, , x1, y1, x2, y2] = hp;
        const cx = (x1 + x2) * 0.5;
        const rw = Math.max(18, Math.min(36, (x2 - x1) * 0.78));
        const rh = Math.max(8, rw * 0.36);
        const teamCol = tm === 0 ? t.teamA : tm === 1 ? t.teamB : t.ballBright;

        // Foot trail (camera-compensated)
        const pTrail = buildPlayerTrail(cData, holderId, f, 20);
        if (pTrail.length > 1) {
          octx.save();
          octx.lineCap = 'round';
          for (let i = 1; i < pTrail.length; i++) {
            const q = i / pTrail.length;
            octx.strokeStyle = teamCol;
            octx.globalAlpha = 0.16 + 0.65 * q;
            octx.lineWidth = 2 + 4 * q;
            octx.beginPath();
            octx.moveTo(pTrail[i - 1][0], pTrail[i - 1][1]);
            octx.lineTo(pTrail[i][0], pTrail[i][1]);
            octx.stroke();
          }
          octx.restore();
        }

        // Glowing spotlight ellipse under feet
        octx.save();
        octx.shadowColor = teamCol;
        octx.shadowBlur = 14;
        octx.beginPath();
        octx.ellipse(cx, y2, rw, rh, 0, 0, Math.PI * 2);
        octx.strokeStyle = '#FFFFFF';
        octx.lineWidth = 5;
        octx.stroke();
        octx.strokeStyle = teamCol;
        octx.lineWidth = 3;
        octx.stroke();
        octx.shadowBlur = 0;

        // Subtle outer pulse ring
        octx.beginPath();
        octx.ellipse(cx, y2, rw + 7, rh + 3, 0, 0, Math.PI * 2);
        octx.strokeStyle = t.ballBright;
        octx.globalAlpha = 0.72;
        octx.lineWidth = 1.6;
        octx.setLineDash([6, 5]);
        octx.stroke();
        octx.setLineDash([]);
        octx.globalAlpha = 1;

        // Overhead arrow & ID pill
        const topY = Math.max(26, y1 - 8);
        octx.fillStyle = teamCol;
        octx.strokeStyle = t.outline;
        octx.lineWidth = 2;
        octx.beginPath();
        octx.moveTo(cx, topY);
        octx.lineTo(cx - 8, topY - 12);
        octx.lineTo(cx + 8, topY - 12);
        octx.closePath();
        octx.fill();
        octx.stroke();

        const badge = `#${holderId} · ĐỘI ${tm === 0 ? 'A' : tm === 1 ? 'B' : '?'}`;
        octx.font = '700 12px Cascadia Mono, Consolas, monospace';
        const bw = octx.measureText(badge).width + 14;
        octx.fillStyle = teamCol;
        octx.fillRect(cx - bw / 2, topY - 34, bw, 20);
        octx.strokeStyle = '#FFFFFF';
        octx.lineWidth = 1.4;
        octx.strokeRect(cx - bw / 2, topY - 34, bw, 20);
        octx.fillStyle = '#FFFFFF';
        octx.textAlign = 'center';
        octx.fillText(badge, cx, topY - 20);
        octx.restore();
      }
    }

    // 4. Camera-compensated Ball Trail from ../ball_trail/tracks.js
    const btClip = clips[currentClipIdx];
    const [pts, btMulti] = btClip.frames[f];
    const lastPt = pts.length ? pts[pts.length - 1] : null;
    const isInterp = lastPt ? Boolean(lastPt[2]) : false;
    const isMulti = Boolean(multi || btMulti);
    const ballCol = !lastPt ? t.dead : isInterp ? t.interp : isMulti ? t.multi : t.ballBright;

    if (layers.ball && lastPt) {
      const [bx, by] = lastPt;
      octx.save();
      octx.lineCap = 'round';
      // Clip inner ball pixels so trail doesn't obscure the real ball
      octx.save();
      octx.beginPath();
      octx.rect(0, 0, VW, VH);
      octx.moveTo(bx + 11, by);
      octx.arc(bx, by, 11, 0, Math.PI * 2);
      octx.clip('evenodd');
      for (let i = 1; i < pts.length; i++) {
        const [ax, ay, ak] = pts[i - 1];
        const [ux, uy, uk] = pts[i];
        const q = i / pts.length;
        octx.strokeStyle = (ak || uk) ? t.interp : isMulti ? t.multi : q < 0.45 ? t.cyan : t.ballBright;
        octx.lineWidth = 2 + 3.2 * q;
        octx.globalAlpha = 0.42 + 0.58 * q;
        octx.setLineDash((ak || uk) ? [2, 8] : []);
        octx.beginPath();
        octx.moveTo(ax, ay);
        octx.lineTo(ux, uy);
        octx.stroke();
      }
      octx.restore();

      const drawRing = (rx, ry, r) => {
        octx.setLineDash(isInterp ? [6, 6] : []);
        octx.beginPath();
        octx.arc(rx, ry, r, 0, Math.PI * 2);
        octx.lineWidth = 5;
        octx.strokeStyle = t.outline;
        octx.stroke();
        octx.lineWidth = 2.6;
        octx.strokeStyle = ballCol;
        octx.stroke();
        octx.setLineDash([]);
      };
      drawRing(bx, by, 15);

      // Overhead triangle pointer on ball
      if (by > 34) {
        octx.fillStyle = ballCol;
        octx.strokeStyle = t.outline;
        octx.lineWidth = 2;
        octx.beginPath();
        octx.moveTo(bx, by - 20);
        octx.lineTo(bx - 7, by - 31);
        octx.lineTo(bx + 7, by - 31);
        octx.closePath();
        octx.fill();
        octx.stroke();
      }

      // 2x close-up zoom inset opposite the ball
      if (layers.zoom && video.readyState >= 2) {
        const sx = Math.max(0, Math.min(bx - 56, VW - 112));
        const sy = Math.max(0, Math.min(by - 32, VH - 64));
        const left = bx > VW * 0.65 ? 24 : VW - 250;
        const top = 472;
        octx.fillStyle = t.outline;
        octx.fillRect(left - 3, top - 3, 230, 154);
        octx.strokeStyle = ballCol;
        octx.lineWidth = 1.5;
        octx.strokeRect(left - 3, top - 3, 230, 154);
        octx.drawImage(video, sx, sy, 112, 64, left, top, 224, 128);
        drawRing(left + 2 * (bx - sx), top + 2 * (by - sy), 20);
        octx.font = '700 11px Cascadia Mono, Consolas, monospace';
        octx.fillStyle = '#FFFFFF';
        octx.fillText('CẬN CẢNH', left + 6, top + 144);
        octx.fillStyle = ballCol;
        octx.textAlign = 'right';
        octx.fillText('2×', left + 218, top + 144);
        octx.textAlign = 'left';
      }
      octx.restore();
    }

    // Update header/status UI
    const badge = $('stateBadge');
    if (state === 'restart' || state === 'boundary') {
      badge.dataset.state = 'dead';
      badge.textContent = state === 'restart' ? 'Bóng chết · Restart' : 'Ngoài biên';
    } else if (isMulti) {
      badge.dataset.state = 'multi';
      badge.textContent = 'Nhiều ứng viên bóng';
    } else if (!lastPt) {
      badge.dataset.state = 'lost';
      badge.textContent = 'Mất dấu bóng';
    } else if (isInterp) {
      badge.dataset.state = 'interp';
      badge.textContent = 'Bóng nội suy';
    } else {
      badge.dataset.state = 'live';
      badge.textContent = isControl ? 'Kiểm soát rõ' : 'Đang bám bóng';
    }

    const hpPill = $('holderPill');
    const hcJersey = $('hcJersey');
    if (isControl) {
      const tmName = holderTeam === 0 ? 'ĐỘI A' : holderTeam === 1 ? 'ĐỘI B' : 'CHƯA RÕ';
      hpPill.textContent = `GIỮ BÓNG #${holderId} (${tmName})`;
      hpPill.className = 'holder-pill ' + (holderTeam === 0 ? 'active-a' : holderTeam === 1 ? 'active-b' : '');
      hcJersey.textContent = '#' + holderId;
      hcJersey.className = 'hc-jersey ' + (holderTeam === 0 ? 'team-a' : holderTeam === 1 ? 'team-b' : '');
      $('hcTeam').textContent = `${tmName} · Trạng thái: CONTROL`;
      const hp = framePlayers.find(p => p[0] === holderId);
      const posTxt = hp && hp[7] !== null && hp[8] !== null
        ? `Tọa độ sân: (${hp[7].toFixed(1)} m, ${hp[8].toFixed(1)} m)`
        : 'Đang hiển thị Spotlight trên video';
      $('hcPos').textContent = posTxt;
    } else {
      hpPill.textContent = state === 'duel' ? 'Tranh chấp (duel)' : 'Chưa rõ người giữ';
      hpPill.className = 'holder-pill';
      hcJersey.textContent = '--';
      hcJersey.className = 'hc-jersey';
      $('hcTeam').textContent = `Trạng thái hiện tại: ${state.toUpperCase()}`;
      $('hcPos').textContent = 'Spotlight tắt để tránh gán sai khi bóng chết/tranh chấp';
    }
  }

  function formatClock(sec) {
    const m = Math.floor(sec / 60);
    const s = (sec % 60).toFixed(2).padStart(5, '0');
    return `${String(m).padStart(2, '0')}:${s}`;
  }

  function renderFrame(gf, force = false) {
    if (!force && gf === lastFrame) return;
    lastFrame = gf;
    const cIdx = Math.min(clipCount - 1, Math.floor(gf / CLIP_LEN));
    const f = gf % CLIP_LEN;
    const cData = clipData[cIdx];

    if (cIdx !== currentClipIdx) {
      currentClipIdx = cIdx;
      distIds = [];
      updateDistButton('📏 Click 2 cầu thủ trên sân để đo (m)', false);
      populateTrackSelector(cIdx);
      lastHeatRenderKey = '';
      clipTabEls.forEach((el, i) => el.classList.toggle('active', i === cIdx));
      renderEditorial(cIdx);
    }

    scrubber.value = String(f);
    $('sbClip').textContent = String(cData.clip);
    $('sbClock').textContent = formatClock(f / FPS);
    $('sbFrame').textContent = String(f);
    $('transportMeta').textContent = `Clip ${cData.clip} · ${formatClock(f / FPS)} / 00:30.00`;

    const possRow = cData.poss[f];
    const holderId = possRow[0] === 'control' ? possRow[1] : -1;
    const t = THEMES[currentTheme];

    drawOverlay(cData, f, holderId, possRow, t);
    drawMinimap(cData, f, holderId, possRow, t);
    renderDualHeatmaps(cIdx, f, t);
    renderTacGraph(cIdx, f);
  }

  // Event sync
  const redraw = () => renderFrame(currentGlobalFrame(), true);
  ['loadeddata', 'seeked', 'pause'].forEach(ev => video.addEventListener(ev, redraw));

  function seekInitialHighlight() {
    video.currentTime = clipData[0].start / FPS;
    renderFrame(clipData[0].start, true);
  }

  // Initial setup
  clipTabEls[0].classList.add('active');
  populateTrackSelector(0);
  applyTheme('turf-chalk');
  renderBarcode(0);
  renderEditorial(0);
  if (video.readyState >= 1) seekInitialHighlight();
  else video.addEventListener('loadedmetadata', seekInitialHighlight, { once: true });

  // Frame callback loop
  if (video.requestVideoFrameCallback) {
    const tick = (_, meta) => {
      const gf = Math.max(0, Math.min(TOTAL_FRAMES - 1, Math.floor(meta.mediaTime * FPS + 0.0001)));
      renderFrame(gf, false);
      video.requestVideoFrameCallback(tick);
    };
    video.requestVideoFrameCallback(tick);
  } else {
    const tick = () => {
      renderFrame(currentGlobalFrame(), false);
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
})();
