'use strict';

const $ = id => document.getElementById(id);
const COLORS = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#D55E00', '#56B4E9'];
const INK = '#162d3d', MUTED = '#516677', GRID = '#e5ebef';
const C_OURS = '#0072b2', C_WSST_U = '#d93848', C_WSST_T = '#e69f00', C_TEAL = '#087b78', C_GREEN = '#009e73';

const PROTO_LABELS = {
  offline_high: '高精离线模式',
  offline_std: '标准离线模式',
  online_causal: '实时在线模式（无未来延迟）',
  online_zero_buf: '零缓冲逐秒模式',
  single_win: '单窗独立模式'
};

const state = {
  overview: null,
  record: null,
  proto: 'offline_high',
  cohort: 'all',
  sort: 'id',
  position: 0,
  roi: 0,
  mode: 'exposure',
  subjRef: 'wsst_unet',
  timer: null,
  loading: false,
  // Cross-dataset lab state
  crossMetric: 'off_1hz',
  crossTab: 'physdrive',
  crossSubMode: 'scenario',
  crossM48ExS48: false,
  crossViplMode: 'strata',
  crossProto: 'off',
  crossFilter: 'all',
  crossSort: 'gain_desc',
  crossClipId: null,
  crossClipCursor: null,
  crossBundles: new Map(),
};

const recordCache = new Map();
const pendingRecords = new Map();
const pendingCross = new Map();
const geometry = {};
let requestNumber = 0;

// ---------------------------------------------------------------------------
// Offline-friendly script data loaders (work identically on file:// & http://)
// ---------------------------------------------------------------------------
window.__RPPG_REGISTER_RECORD__ = function (id, rawPayload) {
  const unpacked = unpackRecord(rawPayload);
  recordCache.set(id, unpacked);
  if (recordCache.size > 8) recordCache.delete(recordCache.keys().next().value);
  const p = pendingRecords.get(id);
  if (p) {
    pendingRecords.delete(id);
    p.resolve(unpacked);
  }
};

window.__RPPG_REGISTER_CROSS__ = function (key, payload) {
  state.crossBundles.set(key, payload);
  const p = pendingCross.get(key);
  if (p) {
    pendingCross.delete(key);
    p.resolve(payload);
  }
};

function loadScriptData(src, map, key) {
  return new Promise((resolve, reject) => {
    map.set(key, { resolve, reject });
    const script = document.createElement('script');
    script.src = src;
    script.async = true;
    script.onload = () => {
      script.remove();
      if (map.has(key)) {
        map.delete(key);
        reject(new Error(`数据包未触发注册回调：${src}`));
      }
    };
    script.onerror = () => {
      script.remove();
      map.delete(key);
      reject(new Error(`无法载入数据包：${src}（请确认已完整解压包含 data/ 目录的离线包）`));
    };
    document.head.appendChild(script);
  });
}

// ---------------------------------------------------------------------------
// Endian-safe Base64 TypedArray Decoders
// ---------------------------------------------------------------------------
function b64ToView(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new DataView(bytes.buffer);
}

function decodeU16(b64) {
  const dv = b64ToView(b64);
  const n = dv.byteLength >> 1;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = dv.getUint16(i << 1, true);
  return out;
}

function decodeHR(b64, scale = 200, sentinel = 65535) {
  const raw = decodeU16(b64);
  const out = new Array(raw.length);
  const inv = 1 / scale;
  for (let i = 0; i < raw.length; i++) {
    out[i] = raw[i] === sentinel ? NaN : raw[i] * inv;
  }
  return out;
}

function unpackRecord(raw) {
  if (!raw || raw.v !== 4) return raw;
  const T = raw.n_seconds;
  const sc = raw.hr_scale || 200, sent = raw.hr_sentinel || 65535;
  const label = decodeHR(raw.label_b64, sc, sent);
  const protocols = {};
  for (const [k, v] of Object.entries(raw.protocols_b64)) protocols[k] = decodeHR(v, sc, sent);
  const wsst_unet = {};
  for (const [k, v] of Object.entries(raw.wsst_unet_b64)) wsst_unet[k] = decodeHR(v, sc, sent);
  const wsst_transunet = {};
  for (const [k, v] of Object.entries(raw.wsst_transunet_b64)) wsst_transunet[k] = decodeHR(v, sc, sent);
  const alt_streams = {};
  for (const [k, v] of Object.entries(raw.alt_streams_b64 || {})) alt_streams[k] = decodeHR(v, sc, sent);

  const expFlat = decodeU16(raw.exposure_b64);
  const exposure = new Array(T);
  let p = 0;
  for (let t = 0; t < T; t++) {
    const mat = new Array(14);
    for (let r = 0; r < 14; r++) {
      const row = new Array(6);
      for (let e = 0; e < 6; e++) row[e] = expFlat[p++] / 65535;
      mat[r] = row;
    }
    exposure[t] = mat;
  }

  const roiFlat = decodeU16(raw.roi_b64);
  const roi = new Array(T);
  p = 0;
  for (let t = 0; t < T; t++) {
    const row = new Array(14);
    for (let r = 0; r < 14; r++) row[r] = roiFlat[p++] / 65535;
    roi[t] = row;
  }

  return {
    ...raw,
    label,
    prediction: protocols.offline_high,
    protocols,
    wsst_unet,
    wsst_transunet,
    alt_streams,
    exposure,
    roi,
  };
}

// ---------------------------------------------------------------------------
// Core Utility Helpers
// ---------------------------------------------------------------------------
function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}
function nearest(values, target) {
  let best = 0;
  for (let i = 1; i < values.length; i++) {
    if (Math.abs(values[i] - target) < Math.abs(values[best] - target)) best = i;
  }
  return best;
}
function text(id, value) { const el = $(id); if (el) el.textContent = value; }
function option(value, label) {
  const node = document.createElement('option');
  node.value = value;
  node.textContent = label;
  return node;
}
function fmtNum(v, d = 4) { return (v === null || v === undefined || !Number.isFinite(v)) ? '—' : v.toFixed(d); }
function fmtPctDrop(ours, base) {
  if (!Number.isFinite(ours) || !Number.isFinite(base) || base <= 0) return '—';
  const pct = (ours - base) / base * 100;
  return (pct >= 0 ? '+' : '') + pct.toFixed(1) + '%';
}
function currentTime() { return state.record.time[state.position]; }
function currentPredSeries() {
  if (!state.record) return [];
  return state.record.protocols?.[state.proto] || state.record.prediction;
}
function contribution() {
  return Array.from({ length: 6 }, (_, e) =>
    state.record.roi[state.position].reduce((sum, beta, r) => sum + beta * state.record.exposure[state.position][r][e], 0)
  );
}

function showError(error) {
  $('error').hidden = false;
  $('error').textContent = String(error?.message || error) +
    '\n若您正在使用离线压缩包，请先完整解压整个文件夹后再双击 index.html（请勿在压缩软件预览窗口内直接打开）。';
}
function stop() {
  if (state.timer) clearInterval(state.timer);
  state.timer = null;
  text('play', '播放');
}
function controls(enabled) {
  ['cohort-filter', 'subject', 'record', 'record-sort', 'previous', 'play', 'next', 'time', 'roi-select', 'download-csv', 'download-png']
    .forEach(id => { if ($(id)) $(id).disabled = !enabled; });
}

function fit(id, pad = {}) {
  const canvas = $(id);
  const width = Math.max(250, Math.round(canvas.getBoundingClientRect().width || 680));
  const height = Math.round(parseFloat(getComputedStyle(canvas).height) || 240);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, width, height);
  ctx.font = '12px system-ui, -apple-system, sans-serif';
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  return { canvas, ctx, w: width, h: height, L: pad.L ?? 48, R: pad.R ?? 16, T: pad.T ?? 18, B: pad.B ?? 31 };
}

function lines(id, xValues, series, options = {}) {
  const g = fit(id, options.pad);
  const { ctx, w, h, L, R, T, B } = g;
  const xlo = options.xlo ?? xValues[0];
  const xhi = options.xhi ?? (xValues[xValues.length - 1] + 1);
  const ylo = options.min ?? 0;
  const yhi = options.max ?? 1;
  const x = t => L + (t - xlo) / (xhi - xlo || 1) * (w - L - R);
  const y = v => h - B - (v - ylo) / (yhi - ylo || 1) * (h - T - B);
  geometry[id] = { ...g, xlo, xhi, ylo, yhi };

  if (options.highlight) {
    ctx.fillStyle = '#e8f3fa';
    ctx.fillRect(x(options.highlight[0]), T, x(options.highlight[1]) - x(options.highlight[0]), h - T - B);
  }
  const nTicksY = options.yTicks ?? 4;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= nTicksY; i++) {
    const v = ylo + (yhi - ylo) * i / nTicksY;
    const yy = y(v);
    ctx.strokeStyle = GRID;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(L, yy); ctx.lineTo(w - R, yy); ctx.stroke();
    ctx.fillStyle = MUTED;
    ctx.fillText(options.yFormat ? options.yFormat(v) : v.toFixed(yhi <= 1.2 ? 2 : 0), L - 8, yy);
  }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'alphabetic';
  for (let i = 0; i <= 4; i++) {
    const v = xlo + (xhi - xlo) * i / 4;
    ctx.fillStyle = MUTED;
    ctx.fillText(Math.round(v) + (options.xUnit ?? 's'), Math.min(w - R - 6, Math.max(L + 5, x(v))), h - 8);
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(L, T, w - L - R, h - T - B);
  ctx.clip();
  for (const item of series) {
    const xv = item.xValues || xValues;
    ctx.strokeStyle = item.color;
    ctx.lineWidth = item.width || 1.5;
    ctx.setLineDash(item.dash || []);
    ctx.globalAlpha = item.alpha ?? 1.0;
    ctx.beginPath();
    let started = false;
    item.values.forEach((v, i) => {
      if (!Number.isFinite(v)) { started = false; return; }
      const px = x(xv[i]), py = y(v);
      if (!started || (options.breakGaps !== false && i > 0 && xv[i] - xv[i - 1] > 1.01)) {
        ctx.moveTo(px, py);
        started = true;
      } else {
        ctx.lineTo(px, py);
      }
    });
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.globalAlpha = 1.0;

  if (options.cursor !== undefined && options.cursor !== null) {
    ctx.strokeStyle = '#1f3647';
    ctx.lineWidth = 1.25;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(x(options.cursor + 0.5), T);
    ctx.lineTo(x(options.cursor + 0.5), h - B);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.restore();
  return g;
}

function drawGroupedBars(canvasId, groups, seriesSpecs, options = {}) {
  const g = fit(canvasId, { L: options.L ?? 46, R: options.R ?? 16, T: options.T ?? 28, B: options.B ?? 48 });
  const { ctx, w, h, L, R, T, B } = g;
  const allVals = [];
  groups.forEach(gr => seriesSpecs.forEach(s => {
    const v = gr[s.key];
    if (Number.isFinite(v)) allVals.push(v);
  }));
  const maxVal = (options.max || Math.max(...allVals, 1)) * 1.18;
  const y = v => h - B - (v / maxVal) * (h - T - B);
  const groupW = (w - L - R) / Math.max(1, groups.length);

  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= 4; i++) {
    const v = maxVal * i / 4;
    const yy = y(v);
    ctx.strokeStyle = GRID;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(L, yy); ctx.lineTo(w - R, yy); ctx.stroke();
    ctx.fillStyle = MUTED;
    ctx.fillText(v.toFixed(maxVal < 5 ? 1 : 0), L - 7, yy);
  }
  if (options.refLine && Number.isFinite(options.refLine.value)) {
    const ry = y(options.refLine.value);
    ctx.strokeStyle = options.refLine.color || '#516677';
    ctx.lineWidth = 1.4;
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(L, ry); ctx.lineTo(w - R, ry); ctx.stroke();
    ctx.setLineDash([]);
  }

  const hits = [];
  groups.forEach((gr, gi) => {
    const gx = L + gi * groupW;
    const activeSpecs = seriesSpecs.filter(s => Number.isFinite(gr[s.key]));
    const innerPad = Math.max(6, groupW * 0.14);
    const usable = Math.max(12, groupW - innerPad * 2);
    const gap = Math.min(5, usable * 0.08);
    const bw = Math.max(6, (usable - gap * (activeSpecs.length - 1)) / Math.max(1, activeSpecs.length));
    const startX = gx + (groupW - (bw * activeSpecs.length + gap * Math.max(0, activeSpecs.length - 1))) / 2;

    if (options.activeKey && gr.key === options.activeKey) {
      ctx.fillStyle = 'rgba(0,114,178,0.06)';
      ctx.fillRect(gx + 2, T - 4, groupW - 4, h - T - B + 4);
    }

    activeSpecs.forEach((sp, si) => {
      const val = gr[sp.key];
      const bx = startX + si * (bw + gap);
      const by = y(val);
      const bh = Math.max(1, h - B - by);
      ctx.fillStyle = sp.color;
      ctx.fillRect(bx, by, bw, bh);
      if (bw >= 14 && groups.length <= 15) {
        ctx.fillStyle = INK;
        ctx.font = '10.5px system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(val.toFixed(val < 10 ? 2 : 1), bx + bw / 2, by - 2);
      }
    });

    if (options.badgeFn) {
      const bText = options.badgeFn(gr);
      if (bText) {
        ctx.fillStyle = '#0f7b52';
        ctx.font = 'bold 11px system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillText(bText, gx + groupW / 2, 6);
      }
    }

    ctx.font = groups.length > 10 ? '10.5px system-ui, sans-serif' : '11.5px system-ui, sans-serif';
    ctx.fillStyle = (options.activeKey && gr.key === options.activeKey) ? C_OURS : INK;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    String(gr.label).split('\n').forEach((ln, li) => {
      ctx.fillText(ln, gx + groupW / 2, h - B + 7 + li * 14);
    });
    hits.push({ x0: gx, x1: gx + groupW, group: gr });
  });

  if (options.refLine && Number.isFinite(options.refLine.value)) {
    const ry = y(options.refLine.value);
    ctx.font = '600 11px system-ui, sans-serif';
    const tw = ctx.measureText(options.refLine.label).width;
    const lx = w - R - tw - 8, ly = Math.max(T + 2, ry - 20);
    ctx.fillStyle = 'rgba(255,255,255,0.94)';
    ctx.fillRect(lx - 5, ly, tw + 10, 17);
    ctx.strokeStyle = '#c5d6e2';
    ctx.lineWidth = 1;
    ctx.strokeRect(lx - 5, ly, tw + 10, 17);
    ctx.fillStyle = '#334e61';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(options.refLine.label, lx, ly + 8.5);
  }
  geometry[canvasId] = { ...g, hits };
}

// ---------------------------------------------------------------------------
// Main Explorer & Routing Charts
// ---------------------------------------------------------------------------
function drawTimeline() {
  const r = state.record, g = fit('route-timeline'), { ctx, w, h, L, R, B } = g, T = 12;
  const xlo = r.time[0], xhi = r.time[r.time.length - 1] + 1;
  const dx = (w - L - R) / (xhi - xlo), dy = (h - T - B) / 14;
  geometry['route-timeline'] = { ...g, T, xlo, xhi, dy };
  ctx.fillStyle = '#f2f5f7';
  ctx.fillRect(L, T, w - L - R, h - T - B);
  ctx.textBaseline = 'middle';
  for (let roi = 0; roi < 14; roi++) {
    const yy = T + roi * dy;
    ctx.fillStyle = roi === state.roi ? C_OURS : MUTED;
    ctx.textAlign = 'right';
    ctx.fillText('R' + String(roi).padStart(2, '0'), L - 9, yy + dy / 2);
    r.time.forEach((t, i) => {
      ctx.fillStyle = COLORS[argmax(r.exposure[i][roi])];
      ctx.fillRect(L + (t - xlo) * dx, yy, Math.max(0.8, dx + 0.1), dy - 0.7);
    });
  }
  const xx = L + (currentTime() - xlo) * dx;
  ctx.strokeStyle = '#193441';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(xx, T, Math.max(1.5, dx), h - T - B);
  ctx.lineWidth = 1;
  ctx.strokeRect(L, T + state.roi * dy, w - L - R, dy);
  ctx.fillStyle = MUTED;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'alphabetic';
  for (let i = 0; i <= 4; i++) {
    const t = xlo + (xhi - xlo) * i / 4;
    ctx.fillText(Math.round(t) + 's', Math.min(w - R - 5, Math.max(L + 5, L + (t - xlo) * dx)), h - 8);
  }
}

function drawContribution() {
  const { ctx, w, h } = fit('contribution-chart'), values = contribution(), L = 35, R = 56, T = 9, dy = (h - 15) / 6;
  ctx.textBaseline = 'middle';
  values.forEach((v, e) => {
    const yy = T + e * dy;
    ctx.fillStyle = '#f0f4f7';
    ctx.fillRect(L, yy, w - L - R, 22);
    ctx.fillStyle = COLORS[e];
    ctx.fillRect(L, yy, v * (w - L - R), 22);
    ctx.fillStyle = INK;
    ctx.textAlign = 'left';
    ctx.fillText('E' + (e + 1), 2, yy + 11);
    ctx.textAlign = 'right';
    ctx.fillText(v.toFixed(3), w - 2, yy + 11);
  });
}

function drawVertical(id, values, labels, options = {}) {
  const g = fit(id), { ctx, w, h } = g, L = options.L ?? 42, R = 16, T = 18, B = options.B ?? 30;
  const max = Math.max(options.max || 0, ...values) * 1.12 || 1;
  const step = (w - L - R) / values.length;
  ctx.strokeStyle = GRID;
  ctx.beginPath(); ctx.moveTo(L, h - B); ctx.lineTo(w - R, h - B); ctx.stroke();
  ctx.fillStyle = MUTED;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  ctx.fillText(max.toFixed(max <= 1 ? 2 : 1), L - 7, T + 4);
  ctx.fillText('0', L - 7, h - B);
  values.forEach((v, i) => {
    const hh = v / max * (h - T - B), xx = L + step * i + step * 0.16, ww = step * 0.68;
    ctx.fillStyle = options.colors?.[i] || (i === options.selected ? C_OURS : '#7fa8c2');
    ctx.fillRect(xx, h - B - hh, ww, hh);
    ctx.fillStyle = MUTED;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(labels[i], xx + ww / 2, h - B + 8);
  });
  geometry[id] = { ...g, L, R, T, B, step };
}

function drawGlobalClipCharts() {
  if (!state.overview) return;
  const recs = state.overview.records;
  const pts = recs.map(r => {
    const gt = r.clip_gt;
    const pred = r.protocol_clip_pred?.[state.proto] ?? r.clip_pred;
    const absErr = r.protocol_clip_err?.[state.proto] ?? Math.abs(pred - gt);
    return { id: r.id, name: r.name, subject: r.subject, cohort: r.cohort, gt, pred, diff: pred - gt, absErr };
  });

  // 1. Scatter plot
  const gs = fit('clip-scatter', { L: 48, R: 18, T: 18, B: 34 });
  const { ctx, w, h, L, R, T, B } = gs;
  const lo = 45, hi = 130;
  const sx = v => L + (v - lo) / (hi - lo) * (w - L - R);
  const sy = v => h - B - (v - lo) / (hi - lo) * (h - T - B);
  for (let i = 0; i <= 4; i++) {
    const v = lo + (hi - lo) * i / 4;
    ctx.strokeStyle = GRID;
    ctx.beginPath(); ctx.moveTo(L, sy(v)); ctx.lineTo(w - R, sy(v)); ctx.stroke();
    ctx.fillStyle = MUTED; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    ctx.fillText(Math.round(v), L - 7, sy(v));
    ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
    ctx.fillText(Math.round(v), sx(v), h - 9);
  }
  ctx.strokeStyle = '#90a4b3'; ctx.setLineDash([5, 4]);
  ctx.beginPath(); ctx.moveTo(sx(lo), sy(lo)); ctx.lineTo(sx(hi), sy(hi)); ctx.stroke();
  ctx.setLineDash([]);

  const scatterHit = [];
  pts.forEach(p => {
    const px = sx(p.gt), py = sy(p.pred);
    const active = state.record && state.record.id === p.id;
    ctx.beginPath();
    ctx.arc(px, py, active ? 6.2 : 4.2, 0, Math.PI * 2);
    ctx.fillStyle = p.cohort === 'original24' ? 'rgba(0,114,178,0.82)' : 'rgba(0,158,115,0.82)';
    ctx.fill();
    if (active) { ctx.strokeStyle = '#d55e00'; ctx.lineWidth = 2.2; ctx.stroke(); }
    scatterHit.push({ ...p, px, py });
  });
  const pm = state.overview.oof_protocols[state.proto];
  ctx.fillStyle = INK; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
  ctx.fillText(`Clip MAE = ${pm.clip_mae.toFixed(4)} BPM | r = ${pm.clip_pearson.toFixed(4)}`, L + 8, T + 6);
  geometry['clip-scatter'] = { hits: scatterHit };

  // 2. Bland-Altman
  const gb = fit('bland-altman', { L: 48, R: 18, T: 18, B: 34 });
  const cb = gb.ctx;
  const diffs = pts.map(p => p.diff);
  const bias = diffs.reduce((a, b) => a + b, 0) / diffs.length;
  const sd = Math.sqrt(diffs.reduce((a, b) => a + (b - bias) ** 2, 0) / diffs.length) || 0.5;
  const yMax = Math.max(3.2, Math.ceil((Math.max(...diffs.map(Math.abs), Math.abs(bias) + 1.96 * sd) + 0.4)));
  const bx = v => gb.L + (v - lo) / (hi - lo) * (gb.w - gb.L - gb.R);
  const by = v => gb.h - gb.B - (v + yMax) / (2 * yMax) * (gb.h - gb.T - gb.B);

  for (let i = 0; i <= 4; i++) {
    const v = -yMax + 2 * yMax * i / 4;
    cb.strokeStyle = GRID;
    cb.beginPath(); cb.moveTo(gb.L, by(v)); cb.lineTo(gb.w - gb.R, by(v)); cb.stroke();
    cb.fillStyle = MUTED; cb.textAlign = 'right'; cb.textBaseline = 'middle';
    cb.fillText((v >= 0 ? '+' : '') + v.toFixed(1), gb.L - 7, by(v));
  }
  for (let i = 0; i <= 4; i++) {
    const v = lo + (hi - lo) * i / 4;
    cb.fillStyle = MUTED; cb.textAlign = 'center'; cb.textBaseline = 'alphabetic';
    cb.fillText(Math.round(v) + ' BPM', bx(v), gb.h - 9);
  }
  cb.strokeStyle = '#1f313d'; cb.lineWidth = 1.3;
  cb.beginPath(); cb.moveTo(gb.L, by(bias)); cb.lineTo(gb.w - gb.R, by(bias)); cb.stroke();
  cb.strokeStyle = '#d55e00'; cb.setLineDash([5, 4]);
  [bias + 1.96 * sd, bias - 1.96 * sd].forEach(lim => {
    cb.beginPath(); cb.moveTo(gb.L, by(lim)); cb.lineTo(gb.w - gb.R, by(lim)); cb.stroke();
  });
  cb.setLineDash([]);

  const baHit = [];
  pts.forEach(p => {
    const meanHR = 0.5 * (p.gt + p.pred);
    const px = bx(meanHR), py = by(p.diff);
    const active = state.record && state.record.id === p.id;
    cb.beginPath();
    cb.arc(px, py, active ? 6.2 : 4.2, 0, Math.PI * 2);
    cb.fillStyle = p.cohort === 'original24' ? 'rgba(0,114,178,0.82)' : 'rgba(0,158,115,0.82)';
    cb.fill();
    if (active) { cb.strokeStyle = '#d55e00'; cb.lineWidth = 2.2; cb.stroke(); }
    baHit.push({ ...p, px, py });
  });
  cb.fillStyle = INK; cb.textAlign = 'left'; cb.textBaseline = 'top';
  cb.fillText(`Bias = ${bias >= 0 ? '+' : ''}${bias.toFixed(3)} | ±1.96 SD = [${(bias - 1.96 * sd).toFixed(2)}, +${(bias + 1.96 * sd).toFixed(2)}]`, gb.L + 8, gb.T + 6);
  geometry['bland-altman'] = { hits: baHit };

  // 3. 44-Subject Comparison Chart (WSST-UNet & WSST-TransUNet only)
  const subMap = state.overview.oof_protocols[state.proto].subjects;
  const isOnline = state.proto === 'online_causal';
  const refCfg = state.subjRef === 'wsst_trans'
    ? { label: 'WSST-TransUNet (E=6)', color: C_WSST_T, get: s => isOnline ? s.wsst_trans_on_mae : s.wsst_trans_off_mae }
    : { label: 'WSST-UNet (E=6)', color: C_WSST_U, get: s => isOnline ? s.wsst_unet_on_mae : s.wsst_unet_off_mae };

  const rows = state.overview.subject_comparison.map(s => ({
    ...s,
    cur_mae: subMap[s.subject]?.mae ?? s.ours_off_mae,
    ref_mae: refCfg.get(s),
  })).sort((a, b) => a.cur_mae - b.cur_mae);

  const wins = rows.filter(r => r.cur_mae < r.ref_mae).length;
  text('subject-chart-title', `44 名被试逐秒 MAE 对比（圆点 ${refCfg.label} → 蓝/绿柱本方案 · ${wins}/${rows.length} 人胜出）`);

  const gSub = fit('subject-chart', { L: 44, R: 14, T: 18, B: 58 });
  const cs = gSub.ctx;
  const maxY = Math.ceil(Math.max(...rows.map(r => Math.max(r.ref_mae, r.cur_mae))) + 0.5);
  const step = (gSub.w - gSub.L - gSub.R) / rows.length;
  const ySub = v => gSub.h - gSub.B - v / maxY * (gSub.h - gSub.T - gSub.B);

  for (let i = 0; i <= 4; i++) {
    const v = maxY * i / 4;
    cs.strokeStyle = GRID;
    cs.beginPath(); cs.moveTo(gSub.L, ySub(v)); cs.lineTo(gSub.w - gSub.R, ySub(v)); cs.stroke();
    cs.fillStyle = MUTED; cs.textAlign = 'right'; cs.textBaseline = 'middle';
    cs.fillText(v.toFixed(1), gSub.L - 6, ySub(v));
  }

  rows.forEach((item, idx) => {
    const cx = gSub.L + step * (idx + 0.5);
    const bw = Math.max(4, step * 0.62);
    const yCur = ySub(item.cur_mae), yRef = ySub(item.ref_mae);
    const isSel = state.record && state.record.subject === item.subject;

    cs.strokeStyle = item.cur_mae <= item.ref_mae ? 'rgba(217,56,72,0.42)' : 'rgba(81,102,119,0.5)';
    cs.lineWidth = 1.25;
    cs.beginPath(); cs.moveTo(cx, yRef); cs.lineTo(cx, yCur); cs.stroke();

    cs.fillStyle = isSel ? '#d55e00' : (item.cohort === 'original24' ? C_OURS : C_GREEN);
    cs.fillRect(cx - bw / 2, yCur, bw, gSub.h - gSub.B - yCur);

    cs.beginPath(); cs.arc(cx, yRef, 3.2, 0, Math.PI * 2);
    cs.fillStyle = refCfg.color; cs.fill();

    cs.save();
    cs.translate(cx, gSub.h - gSub.B + 6);
    cs.rotate(-Math.PI / 3);
    cs.fillStyle = isSel ? '#d55e00' : MUTED;
    cs.font = '10.5px system-ui, sans-serif';
    cs.textAlign = 'right'; cs.textBaseline = 'middle';
    cs.fillText(item.subject, 0, 0);
    cs.restore();
  });
  geometry['subject-chart'] = { ...gSub, step, rows, refLabel: refCfg.label };
}

function drawCharts() {
  if (!state.record) return;
  const r = state.record, s = state.position, wi = Math.floor(s / 8);
  const pred = currentPredSeries();
  const series = [{ values: r.label, color: '#1f313d', width: 1.8 }];
  const allVals = [...r.label, ...pred];
  const pushVals = arr => { for (const v of arr) if (Number.isFinite(v)) allVals.push(v); };

  if ($('ov-wsst-unet')?.checked && r.wsst_unet?.[state.proto]) {
    const arr = r.wsst_unet[state.proto];
    series.push({ values: arr, color: C_WSST_U, width: 1.45, dash: [5, 3], alpha: 0.9 });
    pushVals(arr);
  }
  if ($('ov-wsst-trans')?.checked && r.wsst_transunet?.[state.proto]) {
    const arr = r.wsst_transunet[state.proto];
    series.push({ values: arr, color: '#d98200', width: 1.3, dash: [2, 2], alpha: 0.85 });
    pushVals(arr);
  }
  if ($('ov-pixexpo')?.checked && r.alt_streams) {
    const arr = state.proto === 'online_causal' ? r.alt_streams.ours_pixexpo_on : r.alt_streams.ours_pixexpo_off;
    if (arr) { series.push({ values: arr, color: C_GREEN, width: 1.45, dash: [6, 3], alpha: 0.88 }); pushVals(arr); }
  }
  if ($('ov-e3')?.checked && r.alt_streams) {
    const arr = state.proto === 'online_causal' ? r.alt_streams.ours_e3_on : r.alt_streams.ours_e3_off;
    if (arr) { series.push({ values: arr, color: '#7c3aed', width: 1.3, dash: [3, 3], alpha: 0.82 }); pushVals(arr); }
  }
  if ($('ov-online')?.checked && r.protocols?.online_causal && state.proto !== 'online_causal') {
    series.push({ values: r.protocols.online_causal, color: C_TEAL, width: 1.4, dash: [3, 2], alpha: 0.9 });
    pushVals(r.protocols.online_causal);
  }
  series.push({ values: pred, color: C_OURS, width: 2.05 });

  const min = Math.floor(Math.min(...allVals) / 10) * 10 - 5;
  const max = Math.ceil(Math.max(...allVals) / 10) * 10 + 5;
  lines('hr-chart', r.time, series, {
    min, max, cursor: currentTime(), highlight: [r.starts[wi], r.starts[wi] + 8]
  });

  drawTimeline();
  drawContribution();
  drawVertical('roi-chart', r.roi[s], Array.from({ length: 14 }, (_, i) => 'R' + String(i).padStart(2, '0')), { selected: state.roi, L: 35 });
  lines('exposure-chart', r.time, COLORS.map((color, e) => ({
    color, values: r.exposure.map(weights => weights[state.roi][e])
  })), { min: 0, max: 1, cursor: currentTime() });
  drawGlobalClipCharts();
}

// ---------------------------------------------------------------------------
// Section 2: Cross-Dataset WSST vs. Ours Comparison Laboratory
// ---------------------------------------------------------------------------
function drawCrossSummaryChart() {
  if (!state.overview?.cross_datasets?.summary_chart) return;
  const rows = state.overview.cross_datasets.summary_chart;
  const keyMap = {
    off_1hz: ['ours_off_1hz', 'wsst_u_off_1hz', 'wsst_t_off_1hz'],
    on_1hz: ['ours_on_1hz', 'wsst_u_on_1hz', 'wsst_t_on_1hz'],
    off_clip: ['ours_off_clip', 'wsst_u_off_clip', 'wsst_t_off_clip'],
    on_clip: ['ours_on_clip', 'wsst_u_on_clip', 'wsst_t_on_clip'],
  }[state.crossMetric];

  const groups = rows.map(r => ({
    key: r.key,
    label: r.label,
    ours: r[keyMap[0]],
    wsst_u: r[keyMap[1]],
    wsst_t: r[keyMap[2]],
  }));

  drawGroupedBars('cross-summary-chart', groups, [
    { key: 'ours', color: C_OURS },
    { key: 'wsst_u', color: C_WSST_U },
    { key: 'wsst_t', color: C_WSST_T },
  ], {
    activeKey: state.crossTab === 'merged48' ? 'merged48' : state.crossTab,
    badgeFn: gr => fmtPctDrop(gr.ours, gr.wsst_u),
    T: 30, B: 46,
  });
}

function buildHtmlTable(headers, rows, rowClasses = []) {
  const table = document.createElement('table');
  const thead = document.createElement('thead');
  const htr = document.createElement('tr');
  headers.forEach(h => { const th = document.createElement('th'); th.textContent = h; htr.append(th); });
  thead.append(htr);
  const tbody = document.createElement('tbody');
  rows.forEach((cells, ri) => {
    const tr = document.createElement('tr');
    if (rowClasses[ri]) tr.className = rowClasses[ri];
    cells.forEach(c => {
      const td = document.createElement('td');
      if (c && typeof c === 'object' && 'text' in c) {
        td.textContent = c.text;
        if (c.cls) td.className = c.cls;
      } else {
        td.textContent = c;
      }
      tr.append(td);
    });
    tbody.append(tr);
  });
  table.append(thead, tbody);
  return table;
}

function renderCrossKpis(items) {
  $('cross-kpis').replaceChildren(...items.map(it => {
    const div = document.createElement('div');
    div.className = 'cross-kpi' + (it.hi ? ' hi' : '');
    const sp = document.createElement('span'); sp.textContent = it.label;
    const b = document.createElement('b'); b.textContent = it.val;
    const sm = document.createElement('small'); sm.textContent = it.sub;
    div.append(sp, b, sm);
    return div;
  }));
}

function setLegend(id, items) {
  $(id).replaceChildren(...items.map(([color, label]) => {
    const sp = document.createElement('span');
    const dot = document.createElement('i');
    dot.style.background = color;
    sp.append(dot, document.createTextNode(label));
    return sp;
  }));
}

function renderCrossSubchart() {
  const cd = state.overview.cross_datasets;
  const tab = state.crossTab;

  if (tab === 'physdrive') {
    const pd = cd.physdrive;
    const factor = state.crossSubMode || 'scenario';
    const rb = pd.robustness[factor];
    const keys = Object.keys(rb.ours_off).sort();
    const nameMap = {
      S: '静默 (S)', T: '说话转头 (T)',
      A: factor === 'vehicle' ? '车型 A' : '路况 A',
      B: factor === 'vehicle' ? '车型 B' : '路况 B',
      C: factor === 'vehicle' ? '车型 C' : '路况 C',
      H: '光照 H', W: '强逆光/低照 W', Y: '光照 Y', Z: '光照 Z',
    };
    const groups = keys.map(k => ({
      key: k,
      label: `${nameMap[k] || k}\n(${rb.ours_off[k].n_clips}段)`,
      ours_off: rb.ours_off[k].clip_mae,
      ours_on: rb.ours_on[k].clip_mae,
      wsst_u: rb.wsst_unet_off[k].clip_mae,
      wsst_t: rb.wsst_trans_off[k].clip_mae,
    }));
    setLegend('cross-subchart-legend', [
      [C_OURS, '本方案高精离线 Clip MAE'],
      [C_TEAL, '本方案实时在线 Clip MAE'],
      [C_WSST_U, 'WSST-UNet 离线 Clip MAE'],
      [C_WSST_T, 'WSST-TransUNet 离线 Clip MAE'],
    ]);
    drawGroupedBars('cross-subchart', groups, [
      { key: 'ours_off', color: C_OURS },
      { key: 'ours_on', color: C_TEAL },
      { key: 'wsst_u', color: C_WSST_U },
      { key: 'wsst_t', color: C_WSST_T },
    ], {
      badgeFn: gr => fmtPctDrop(gr.ours_off, gr.wsst_u),
      refLine: { value: 6.29, label: 'NeurIPS 原文 PhysNet (6.29 BPM)', color: '#516677' },
      T: 28, B: 46,
    });
    text('cross-subchart-caption', '横虚线为 NeurIPS PhysDrive 原文表 2 最优 RGB 基线 PhysNet (6.29 BPM)；本方案在全部 6 种驾驶场景、3 款车型、4 种自然光照与说话转头状态下均大幅领先 WSST-UNet 与 WSST-TransUNet。');
  } else if (tab === 'merged48') {
    const m48 = cd.merged48;
    const rows = m48.subjects.filter(s => !state.crossM48ExS48 || s.subject !== 'S48')
      .map(s => ({ ...s, cur_mae: s.ours_off, ref_mae: s.wsst_off }))
      .sort((a, b) => a.cur_mae - b.cur_mae);
    const wins = rows.filter(r => r.cur_mae < r.ref_mae).length;
    setLegend('cross-subchart-legend', [
      [C_OURS, '队列 A (26人) · 本方案离线 1-Hz MAE'],
      [C_GREEN, '队列 B (22人) · 本方案离线 1-Hz MAE'],
      [C_WSST_U, 'WSST-UNet (E=6) 离线 1-Hz MAE（红点）'],
    ]);
    const g = fit('cross-subchart', { L: 44, R: 14, T: 20, B: 60 });
    const cs = g.ctx;
    const maxY = Math.ceil(Math.max(...rows.map(r => Math.max(r.ref_mae, r.cur_mae))) + 0.5);
    const step = (g.w - g.L - g.R) / rows.length;
    const ySub = v => g.h - g.B - v / maxY * (g.h - g.T - g.B);
    for (let i = 0; i <= 4; i++) {
      const v = maxY * i / 4;
      cs.strokeStyle = GRID;
      cs.beginPath(); cs.moveTo(g.L, ySub(v)); cs.lineTo(g.w - g.R, ySub(v)); cs.stroke();
      cs.fillStyle = MUTED; cs.textAlign = 'right'; cs.textBaseline = 'middle';
      cs.fillText(v.toFixed(1), g.L - 6, ySub(v));
    }
    rows.forEach((item, idx) => {
      const cx = g.L + step * (idx + 0.5);
      const bw = Math.max(4, step * 0.62);
      const yCur = ySub(item.cur_mae), yRef = ySub(item.ref_mae);
      cs.strokeStyle = item.cur_mae <= item.ref_mae ? 'rgba(217,56,72,0.45)' : 'rgba(81,102,119,0.5)';
      cs.lineWidth = 1.2;
      cs.beginPath(); cs.moveTo(cx, yRef); cs.lineTo(cx, yCur); cs.stroke();
      cs.fillStyle = item.subject === 'S48' ? '#d98200' : (item.cohort === 'original26' ? C_OURS : C_GREEN);
      cs.fillRect(cx - bw / 2, yCur, bw, g.h - g.B - yCur);
      cs.beginPath(); cs.arc(cx, yRef, 3.1, 0, Math.PI * 2);
      cs.fillStyle = C_WSST_U; cs.fill();

      cs.save();
      cs.translate(cx, g.h - g.B + 6);
      cs.rotate(-Math.PI / 3);
      cs.fillStyle = item.subject === 'S48' ? '#b85d00' : MUTED;
      cs.font = '10px system-ui, sans-serif';
      cs.textAlign = 'right'; cs.textBaseline = 'middle';
      cs.fillText(item.subject, 0, 0);
      cs.restore();
    });
    geometry['cross-subchart'] = { ...g, step, rows, mode: 'm48_subjects' };
    text('cross-subchart-caption', `当前视图涵盖 ${rows.length} 名被试（本方案在 ${wins}/${rows.length} 人上低于 WSST-UNet）。点击任意被试柱条可直接定位该被试在下方轨迹浏览器中的录像。`);
  } else if (tab === 'pixexpo44') {
    const mx = cd.pixexpo44.matrix_3x3;
    const groups = [
      { key: 'e3', label: 'Single-e3\n(固定单曝光 E=1)', ours: mx[2].e3[0], wu: mx[1].e3[0], wt: mx[0].e3[0] },
      { key: 'pix', label: 'PixExpo44\n(空间复用 E=1)', ours: mx[2].pix[0], wu: mx[1].pix[0], wt: mx[0].pix[0] },
      { key: 'multi', label: 'Multi-E6\n(物理六曝光 E=6)', ours: mx[2].multi[0], wu: mx[1].multi[0], wt: mx[0].multi[0] },
      { key: 'e3_c', label: 'Single-e3\nClip MAE', ours: mx[2].e3[1], wu: mx[1].e3[1], wt: mx[0].e3[1] },
      { key: 'pix_c', label: 'PixExpo44\nClip MAE', ours: mx[2].pix[1], wu: mx[1].pix[1], wt: mx[0].pix[1] },
      { key: 'multi_c', label: 'Multi-E6\nClip MAE', ours: mx[2].multi[1], wu: mx[1].multi[1], wt: mx[0].multi[1] },
    ];
    setLegend('cross-subchart-legend', [
      [C_OURS, '本方案 · Ours (~140K)'],
      [C_WSST_U, 'WSST-UNet (3.74M)'],
      [C_WSST_T, 'WSST-TransUNet (2.38M)'],
    ]);
    drawGroupedBars('cross-subchart', groups, [
      { key: 'ours', color: C_OURS },
      { key: 'wu', color: C_WSST_U },
      { key: 'wt', color: C_WSST_T },
    ], { badgeFn: gr => fmtPctDrop(gr.ours, gr.wu), T: 28, B: 46 });
    text('cross-subchart-caption', '完全配对 5,619 公共窗 3×3 总矩阵：无论是单曝光、空间复用还是物理六曝光，本方案均大幅领先百万级 WSST 基线，且物理六曝光较空间复用仍带来一致增益。');
  } else if (tab === 'merged44_fixed3' || tab === 'ubfc') {
    const src = tab === 'merged44_fixed3' ? cd.merged44_fixed3 : cd.ubfc;
    const oursObj = tab === 'merged44_fixed3' ? src.ours_e3 : src.ours;
    const wuObj = tab === 'merged44_fixed3' ? src.wsst_unet_e3 : src.wsst_unet;
    const wtObj = tab === 'merged44_fixed3' ? src.wsst_transunet_e3 : src.wsst_transunet;
    const protos = tab === 'merged44_fixed3'
      ? [['single_win', '单窗独立\n1-Hz MAE'], ['online_causal', '实时在线\n1-Hz MAE'], ['offline_high', '高精离线\n1-Hz MAE']]
      : [['online_causal', '实时在线\n1-Hz MAE'], ['offline_high', '高精离线\n1-Hz MAE']];
    const groups = [
      ...protos.map(([pk, lb]) => ({ key: pk + '_1', label: lb, ours: oursObj[pk].subject_macro_mae, wu: wuObj[pk].subject_macro_mae, wt: wtObj[pk].subject_macro_mae })),
      ...protos.map(([pk, lb]) => ({ key: pk + '_c', label: lb.replace('1-Hz', 'Clip'), ours: oursObj[pk].clip_mae, wu: wuObj[pk].clip_mae, wt: wtObj[pk].clip_mae })),
    ];
    setLegend('cross-subchart-legend', [
      [C_OURS, '本方案 · Ours (~140K)'],
      [C_WSST_U, 'WSST-UNet (3.74M)'],
      [C_WSST_T, 'WSST-TransUNet (2.38M)'],
    ]);
    drawGroupedBars('cross-subchart', groups, [
      { key: 'ours', color: C_OURS },
      { key: 'wu', color: C_WSST_U },
      { key: 'wt', color: C_WSST_T },
    ], { badgeFn: gr => fmtPctDrop(gr.ours, gr.wu), T: 28, B: 46 });
    text('cross-subchart-caption', tab === 'merged44_fixed3'
      ? '在完全相同的单路固定曝光 (E=1) 严苛输入下，本方案不依赖多曝光增益依然将 1-Hz MAE 压低 44.4%、Clip MAE 压低 53.8%（43/44 人胜出）。'
      : '在干净室内单曝光公开库 UBFC-rPPG 上，复现版 WSST-UNet 表现稳健（验证基线公平性），而本方案在严格实时在线模式下仍显著领先（p=0.017，30/42 胜）。');
  } else if (tab === 'vipl') {
    const vp = cd.vipl;
    if (state.crossViplMode === 'bins') {
      const groups = vp.hr_bins.map(b => ({
        key: b.bin,
        label: b.bin.replace('.0', '').replace('.0', '') + `\n(${Math.round(b.n_sec / 60)}m)`,
        ours: b.ours_mae,
      }));
      setLegend('cross-subchart-legend', [
        [C_OURS, '本方案高精离线 1-Hz MAE (BPM)'],
      ]);
      drawGroupedBars('cross-subchart', groups, [
        { key: 'ours', color: C_OURS },
      ], { T: 24, B: 46 });
      text('cross-subchart-caption', 'VIPL-HR 各真值心率区间误差分布（107 名被试，64,528 秒）：在最核心的 65–95 BPM 生理区间 1-Hz MAE 仅 4.22–4.65 BPM。');
    } else {
      const groups = vp.strata.map(s => ({
        key: s.stratum,
        label: `${s.stratum}\n(${s.clips}段)`,
        ours_on: s.ours_on,
        ours_off: s.ours_off,
      }));
      setLegend('cross-subchart-legend', [
        [C_TEAL, '本方案实时在线 Clip MAE'],
        [C_OURS, '本方案高精离线 Clip MAE'],
      ]);
      drawGroupedBars('cross-subchart', groups, [
        { key: 'ours_on', color: C_TEAL },
        { key: 'ours_off', color: C_OURS },
      ], { T: 24, B: 46 });
      text('cross-subchart-caption', 'VIPL-HR 全部 9 类采集场景与 3 款相机（107 名被试，2,373 段 RGB 视频）实时在线与高精离线 Clip MAE 实测表现。');
    }
  }
}

async function ensureCrossBundle(key) {
  if (state.crossBundles.has(key)) return state.crossBundles.get(key);
  const path = state.overview.cross_datasets[key]?.js_path;
  if (!path) return null;
  text('cross-clip-badge', '正在载入该库真实外层测试轨迹…');
  return loadScriptData(path, pendingCross, key);
}

function getFilteredCrossClips(bundle) {
  let clips = bundle.clips;
  if (state.crossFilter !== 'all') {
    const [fk, fv] = state.crossFilter.split(':');
    clips = clips.filter(c => (fk === 'subject' ? c.subject === fv : String(c.meta?.[fk]) === fv));
  }
  const sort = state.crossSort;
  clips = [...clips];
  if (sort === 'gain_desc') {
    clips.sort((a, b) => (b.gain_vs_wsst ?? -999) - (a.gain_vs_wsst ?? -999));
  } else if (sort === 'ours_asc') {
    clips.sort((a, b) => (a.stats.ours_off?.mae ?? 999) - (b.stats.ours_off?.mae ?? 999));
  } else if (sort === 'ours_desc') {
    clips.sort((a, b) => (b.stats.ours_off?.mae ?? -1) - (a.stats.ours_off?.mae ?? -1));
  }
  return clips;
}

function populateCrossClipFilters(bundle, keepFilter = false) {
  const sel = $('cross-clip-filter');
  const opts = [option('all', `全部录像 (${bundle.clips.length} 段)`)];
  if (state.crossTab === 'physdrive') {
    ['AS', 'AT', 'BS', 'BT', 'CS', 'CT'].forEach(sc => opts.push(option('scenario:' + sc, `场景 ${sc}`)));
    ['A', 'B', 'C'].forEach(v => opts.push(option('vehicle:' + v, `车型 ${v}`)));
    ['H', 'W', 'Y', 'Z'].forEach(l => opts.push(option('lighting:' + l, `光照 ${l}`)));
  } else if (state.crossTab === 'merged48') {
    opts.push(option('cohort:original26', '队列 A · 26人 (79段)'));
    opts.push(option('cohort:new22', '队列 B · 22人 (54段)'));
    ['S22', 'S43', 'S44', 'S45', 'S46', 'S47', 'S48'].forEach(s =>
      opts.push(option('subject:' + s, `★ 新增/合并被试: ${s}`))
    );
  } else if (state.crossTab === 'pixexpo44' || state.crossTab === 'merged44_fixed3') {
    opts.push(option('cohort:original24', '队列 A · 24人 (68段)'));
    opts.push(option('cohort:new20', '队列 B · 20人 (50段)'));
  }
  $('cross-filter-wrap').hidden = opts.length <= 1;
  sel.replaceChildren(...opts);
  if (keepFilter && [...opts].some(o => o.value === state.crossFilter)) {
    sel.value = state.crossFilter;
  } else {
    state.crossFilter = 'all';
    sel.value = 'all';
  }
}

function populateCrossClipSelect(bundle, targetId = null) {
  const clips = getFilteredCrossClips(bundle);
  const sel = $('cross-clip-select');
  sel.replaceChildren(...clips.map(c => {
    const om = c.stats.ours_off?.mae;
    const wm = c.stats.wsst_unet_off?.mae;
    const tag = c.meta?.scenario ? `[${c.meta.scenario}/${c.meta.vehicle}/${c.meta.lighting}] ` : '';
    const diffStr = (om != null && wm != null) ? `本方案 ${om.toFixed(2)} vs WSST ${wm.toFixed(2)}` : `本方案 ${fmtNum(om, 2)}`;
    return option(c.id, `${tag}${c.name} (${c.n_seconds}s · ${diffStr})`);
  }));
  if (targetId && clips.some(c => c.id === targetId)) {
    sel.value = targetId;
    state.crossClipId = targetId;
  } else if (clips.length) {
    sel.value = clips[0].id;
    state.crossClipId = clips[0].id;
  } else {
    state.crossClipId = null;
  }
}

function drawCrossClipChart() {
  const bundle = state.crossBundles.get(state.crossTab);
  if (!bundle || !state.crossClipId) return;
  const clip = bundle.clips.find(c => c.id === state.crossClipId);
  if (!clip) return;

  const sc = bundle.hr_scale || 200, sent = bundle.hr_sentinel || 65535;
  const timeSec = [];
  for (const st of clip.starts) for (let k = 0; k < 8; k++) timeSec.push(st + k);
  const gt = decodeHR(clip.gt_b64, sc, sent);
  const isOn = state.crossProto === 'on';
  const oursKey = isOn ? 'ours_on' : 'ours_off';
  const wuKey = isOn ? 'wsst_unet_on' : 'wsst_unet_off';
  const wtKey = isOn && clip.series_b64.wsst_trans_on ? 'wsst_trans_on' : 'wsst_trans_off';

  const ours = decodeHR(clip.series_b64[oursKey], sc, sent);
  const wu = clip.series_b64[wuKey] ? decodeHR(clip.series_b64[wuKey], sc, sent) : null;
  const wt = clip.series_b64[wtKey] ? decodeHR(clip.series_b64[wtKey], sc, sent) : null;
  const oursMulti = (!isOn && clip.series_b64.ours_multi_off) ? decodeHR(clip.series_b64.ours_multi_off, sc, sent) : null;

  const series = [{ values: gt, color: '#1f313d', width: 1.85 }];
  const legendItems = [['#1f313d', '参考真值 HR']];
  const allVals = [...gt, ...ours];
  if (wu) {
    series.push({ values: wu, color: C_WSST_U, width: 1.45, dash: [5, 3], alpha: 0.9 });
    legendItems.push([C_WSST_U, `WSST-UNet (${isOn ? '在线' : '离线'})`]);
    allVals.push(...wu);
  }
  if (wt) {
    series.push({ values: wt, color: C_WSST_T, width: 1.3, dash: [2, 2], alpha: 0.85 });
    legendItems.push([C_WSST_T, 'WSST-TransUNet']);
    allVals.push(...wt);
  }
  if (oursMulti) {
    series.push({ values: oursMulti, color: C_GREEN, width: 1.45, dash: [6, 3], alpha: 0.88 });
    legendItems.push([C_GREEN, '本方案 Multi-E6 (对照)']);
    allVals.push(...oursMulti);
  }
  series.push({ values: ours, color: C_OURS, width: 2.05 });
  legendItems.splice(1, 0, [C_OURS, `本方案 Ours (${isOn ? '在线' : '离线'})`]);

  setLegend('cross-clip-legend', legendItems);
  const finiteVals = allVals.filter(Number.isFinite);
  const min = Math.floor(Math.min(...finiteVals) / 10) * 10 - 5;
  const max = Math.ceil(Math.max(...finiteVals) / 10) * 10 + 5;
  const cursorIdx = state.crossClipCursor != null ? Math.min(timeSec.length - 1, Math.max(0, state.crossClipCursor)) : null;

  lines('cross-clip-chart', timeSec, series, {
    min, max, cursor: cursorIdx != null ? timeSec[cursorIdx] : undefined,
  });
  geometry['cross-clip-chart'].clipData = { clip, timeSec, gt, ours, wu, wt, oursMulti };

  const sv = clip.stats[oursKey], swu = clip.stats[wuKey], swt = clip.stats[wtKey];
  text('cross-clip-badge', `${clip.subject} · ${clip.n_seconds}s · 本方案 1-Hz ${fmtNum(sv?.mae, 2)} / Clip ${fmtNum(sv?.clip_abs_err, 2)} vs WSST-UNet ${fmtNum(swu?.mae, 2)} / ${fmtNum(swu?.clip_abs_err, 2)}`);

  if (cursorIdx != null) {
    const t = timeSec[cursorIdx];
    let msg = `${clip.name} @ ${t}s：真值 ${gt[cursorIdx].toFixed(2)} BPM | 本方案 ${ours[cursorIdx].toFixed(2)} (Δ ${(ours[cursorIdx] - gt[cursorIdx] >= 0 ? '+' : '')}${(ours[cursorIdx] - gt[cursorIdx]).toFixed(2)})`;
    if (wu) msg += ` | WSST-UNet ${wu[cursorIdx].toFixed(2)} (Δ ${(wu[cursorIdx] - gt[cursorIdx] >= 0 ? '+' : '')}${(wu[cursorIdx] - gt[cursorIdx]).toFixed(2)})`;
    if (wt) msg += ` | WSST-TransUNet ${wt[cursorIdx].toFixed(2)}`;
    if (oursMulti) msg += ` | 本方案 Multi-E6 ${oursMulti[cursorIdx].toFixed(2)}`;
    text('cross-clip-readout', msg);
  } else {
    let msg = `整段统计（${clip.name}，${clip.n_seconds}s，真值均值 ${clip.clip_gt.toFixed(2)} BPM）：` +
      `本方案 1-Hz MAE ${fmtNum(sv?.mae, 3)} / Clip 误差 ${fmtNum(sv?.clip_abs_err, 3)} BPM`;
    if (swu) msg += ` | WSST-UNet 1-Hz MAE ${fmtNum(swu.mae, 3)} / Clip 误差 ${fmtNum(swu.clip_abs_err, 3)} BPM`;
    if (swt) msg += ` | WSST-TransUNet 1-Hz MAE ${fmtNum(swt.mae, 3)} BPM`;
    msg += ' — 点击曲线任意时刻读取该秒数值。';
    text('cross-clip-readout', msg);
  }
}

async function renderCrossTab(tabKey) {
  state.crossTab = tabKey;
  state.crossClipCursor = null;
  document.querySelectorAll('[data-cross-tab]').forEach(btn => {
    const act = btn.dataset.crossTab === tabKey;
    btn.classList.toggle('active', act);
    btn.setAttribute('aria-selected', String(act));
  });
  drawCrossSummaryChart();

  const cd = state.overview.cross_datasets;
  const subCtrls = $('cross-subchart-controls');
  subCtrls.replaceChildren();
  const insightEl = $('cross-insight');
  insightEl.className = 'insight-callout';

  if (tabKey === 'physdrive') {
    const pd = cd.physdrive;
    renderCrossKpis([
      { label: '本方案五折离线 Clip MAE', val: `${pd.ours_oof.offline_high.clip_mae.toFixed(4)} BPM`, sub: `Clip r = ${pd.ours_oof.offline_high.clip_pearson.toFixed(4)} · 较 WSST-UNet −29.0%`, hi: true },
      { label: '本方案实时在线 1-Hz MAE', val: `${pd.ours_oof.online_causal.subject_macro_mae.toFixed(4)} BPM`, sub: 'vs WSST-UNet 9.5927 (−28.0%, 42/48 驾驶员胜)', hi: true },
      { label: '零样本 Zero-Shot 跨车舱', val: `${pd.zero_shot_e3.offline_high.clip_mae.toFixed(4)} BPM`, sub: '仅用自采数据训练直接测 48 驾驶员，已胜原文 PhysNet (6.29)' },
      { label: '轻量化参数与评测规模', val: '~140K · 24.2h', sub: '48 驾驶员 / 283 段实车驾驶 (87,200s) · 较 WSST 轻 26×' },
    ]);
    insightEl.innerHTML = '<strong>实车驾驶泛化能力验证：</strong>无需任何针对 PhysDrive 的结构或超参调整，本方案仅以自采单曝光数据做<strong>零样本（Zero-Shot）跨车舱迁移</strong>即取得 Clip MAE <code>5.99 BPM</code>（已优于 NeurIPS 原文表 2 监督训练的 <code>PhysNet 6.29 BPM</code>）；经 5 折域内评测离线 Clip MAE 降至 <strong>4.9425 BPM</strong>（<code>r=0.7656</code>），在全部 6 种驾驶场景、3 款车型与 4 类自然光照下显著领先百万参数 <code>WSST-UNet / WSST-TransUNet</code>（<code>p ≤ 0.0002</code>）。';
    text('cross-table-title', 'PhysDrive (48 驾驶员 / 283 段) 零样本跨车舱与五折外层评测完整对照');
    const rows = [
      ['NeurIPS 原文参考 · PhysNet (Table 2 RGB)', '—', '域内评测', '—', '—', '—', '6.2900', '8.9300', '0.6100'],
      ['Zero-Shot 本方案 (仅自采单曝光训练)', '~140K', '高精离线', fmtNum(pd.zero_shot_e3.offline_high.subject_macro_mae), fmtNum(pd.zero_shot_e3.offline_high.pooled_rmse), fmtNum(pd.zero_shot_e3.offline_high.pooled_pearson), fmtNum(pd.zero_shot_e3.offline_high.clip_mae), fmtNum(pd.zero_shot_e3.offline_high.clip_rmse), fmtNum(pd.zero_shot_e3.offline_high.clip_pearson)],
      ['Zero-Shot 本方案 (仅自采 PixExpo 训练)', '~140K', '高精离线', fmtNum(pd.zero_shot_pix.offline_high.subject_macro_mae), fmtNum(pd.zero_shot_pix.offline_high.pooled_rmse), fmtNum(pd.zero_shot_pix.offline_high.pooled_pearson), fmtNum(pd.zero_shot_pix.offline_high.clip_mae), fmtNum(pd.zero_shot_pix.offline_high.clip_rmse), fmtNum(pd.zero_shot_pix.offline_high.clip_pearson)],
      ['WSST-TransUNet (5-Fold OOF)', '2.38M', '实时在线', fmtNum(pd.wsst_transunet_oof.online_causal.subject_macro_mae), fmtNum(pd.wsst_transunet_oof.online_causal.pooled_rmse), fmtNum(pd.wsst_transunet_oof.online_causal.pooled_pearson), fmtNum(pd.wsst_transunet_oof.online_causal.clip_mae), fmtNum(pd.wsst_transunet_oof.online_causal.clip_rmse), fmtNum(pd.wsst_transunet_oof.online_causal.clip_pearson)],
      ['WSST-TransUNet (5-Fold OOF)', '2.38M', '高精离线', fmtNum(pd.wsst_transunet_oof.offline_high.subject_macro_mae), fmtNum(pd.wsst_transunet_oof.offline_high.pooled_rmse), fmtNum(pd.wsst_transunet_oof.offline_high.pooled_pearson), fmtNum(pd.wsst_transunet_oof.offline_high.clip_mae), fmtNum(pd.wsst_transunet_oof.offline_high.clip_rmse), fmtNum(pd.wsst_transunet_oof.offline_high.clip_pearson)],
      ['WSST-UNet (5-Fold OOF)', '3.74M', '实时在线', fmtNum(pd.wsst_unet_oof.online_causal.subject_macro_mae), fmtNum(pd.wsst_unet_oof.online_causal.pooled_rmse), fmtNum(pd.wsst_unet_oof.online_causal.pooled_pearson), fmtNum(pd.wsst_unet_oof.online_causal.clip_mae), fmtNum(pd.wsst_unet_oof.online_causal.clip_rmse), fmtNum(pd.wsst_unet_oof.online_causal.clip_pearson)],
      ['WSST-UNet (5-Fold OOF)', '3.74M', '高精离线', fmtNum(pd.wsst_unet_oof.offline_high.subject_macro_mae), fmtNum(pd.wsst_unet_oof.offline_high.pooled_rmse), fmtNum(pd.wsst_unet_oof.offline_high.pooled_pearson), fmtNum(pd.wsst_unet_oof.offline_high.clip_mae), fmtNum(pd.wsst_unet_oof.offline_high.clip_rmse), fmtNum(pd.wsst_unet_oof.offline_high.clip_pearson)],
      ['本方案 · Ours (5-Fold)', '~140K', '单窗独立', fmtNum(pd.ours_oof.single_win.subject_macro_mae), fmtNum(pd.ours_oof.single_win.pooled_rmse), fmtNum(pd.ours_oof.single_win.pooled_pearson), fmtNum(pd.ours_oof.single_win.clip_mae), fmtNum(pd.ours_oof.single_win.clip_rmse), fmtNum(pd.ours_oof.single_win.clip_pearson)],
      ['本方案 · Ours (5-Fold 实时在线)', '~140K', '实时在线', fmtNum(pd.ours_oof.online_causal.subject_macro_mae), fmtNum(pd.ours_oof.online_causal.pooled_rmse), fmtNum(pd.ours_oof.online_causal.pooled_pearson), fmtNum(pd.ours_oof.online_causal.clip_mae), fmtNum(pd.ours_oof.online_causal.clip_rmse), fmtNum(pd.ours_oof.online_causal.clip_pearson)],
      ['本方案 · Ours (5-Fold 高精离线)', '~140K', '高精离线', fmtNum(pd.ours_oof.offline_high.subject_macro_mae), fmtNum(pd.ours_oof.offline_high.pooled_rmse), fmtNum(pd.ours_oof.offline_high.pooled_pearson), fmtNum(pd.ours_oof.offline_high.clip_mae), fmtNum(pd.ours_oof.offline_high.clip_rmse), fmtNum(pd.ours_oof.offline_high.clip_pearson)],
    ];
    $('cross-table-wrap').replaceChildren(buildHtmlTable(
      ['评测系统 / 设置', '参数量', '评估模式', '1-Hz Macro MAE', '1-Hz RMSE', '1-Hz r', 'Clip MAE', 'Clip RMSE', 'Clip r'],
      rows,
      ['', '', '', 'wsst-row', 'wsst-row', 'wsst-row', 'wsst-row', '', 'highlight-row', 'highlight-row']
    ));

    text('cross-subchart-title', 'PhysDrive 多维度驾驶干扰鲁棒性拆解（Clip MAE 越低越好）');
    [['scenario', '6 驾驶场景 (AS..CT)'], ['vehicle', '3 款实车 (A/B/C)'], ['lighting', '4 类自然光照 (H/W/Y/Z)'], ['motion_state', '静默 S vs 说话 T']].forEach(([fk, lb]) => {
      const b = document.createElement('button');
      b.textContent = lb;
      if (state.crossSubMode === fk) b.className = 'active';
      b.onclick = () => {
        state.crossSubMode = fk;
        subCtrls.querySelectorAll('button').forEach(x => x.classList.toggle('active', x === b));
        renderCrossSubchart();
      };
      subCtrls.append(b);
    });
  } else if (tabKey === 'merged48') {
    const m48 = cd.merged48;
    const oo = m48.outer_oof_protocols.ours;
    const wuo = m48.outer_oof_protocols.wsst_unet_e6;
    renderCrossKpis([
      { label: '48 人全量离线 1-Hz / Clip', val: `${oo.offline_high.subject_macro_mae.toFixed(4)} / ${oo.offline_high.clip_mae.toFixed(4)}`, sub: 'vs WSST-UNet 2.9675 / 1.6443 (−31.2% / −49.3%)', hi: true },
      { label: '47 人敏感性审计 (剔除 S48)', val: `${m48.ex_s48_47.ours_offline.subject_macro_mae.toFixed(4)} / ${m48.ex_s48_47.ours_offline.clip_mae.toFixed(4)}`, sub: 'vs WSST-UNet 2.7744 / 1.4754 (−43.2% / −69.0%)', hi: true },
      { label: '内层五折验证表现', val: '5 / 5 折全胜', sub: '所有 5 个独立验证折均较 WSST-UNet 大幅降错' },
      { label: '外层被试胜负比', val: '43 / 48 (47/48 标准离线)', sub: '跨 48 位独立受试者 133 段录像 (14.1 小时)' },
    ]);
    insightEl.className = 'insight-callout warn';
    insightEl.innerHTML = '<strong>48 人扩展队列敏感性分析：</strong>新增/合并的 7 位被试（<code>S22</code>、<code>S43–S48</code>）中，6 位被试均表现优异（如 <code>S46 0.42/0.07</code>、<code>S45 1.14/0.05</code>、<code>S47 3.10 vs WSST 7.51</code>）；唯独单名被试 <code>S48</code> 经 ECG 与参考心率双重确认属于<strong>极低静息窦性心动过缓（46.7–55.1 BPM）</strong>，在剧烈运动+闪烁下产生异常偏高误差。剔除该单名特殊样本后，其余 <strong>47 人 1-Hz MAE 为 1.5747 BPM（Clip MAE 0.4576 BPM）</strong>，与 44 人主库（<code>1.5616 BPM</code>）高度一致！';
    text('cross-table-title', 'merged48 (48 人 / 133 段 / 50,792s) 外层五折全模式 & 新增被试对照');
    const rows = [
      ['WSST-UNet (Multi-E6 · 3.74M)', '单窗独立', fmtNum(wuo.single_win.subject_macro_mae), fmtNum(wuo.single_win.pooled_rmse), fmtNum(wuo.single_win.pooled_pearson), fmtNum(wuo.single_win.clip_mae), fmtNum(wuo.single_win.clip_pearson), '45/3/48'],
      ['本方案 · Ours (~140K)', '单窗独立', fmtNum(oo.single_win.subject_macro_mae), fmtNum(oo.single_win.pooled_rmse), fmtNum(oo.single_win.pooled_pearson), fmtNum(oo.single_win.clip_mae), fmtNum(oo.single_win.clip_pearson), { text: fmtPctDrop(oo.single_win.subject_macro_mae, wuo.single_win.subject_macro_mae), cls: 'good-cell' }],
      ['WSST-UNet (Multi-E6 · 3.74M)', '实时在线', fmtNum(wuo.online_causal.subject_macro_mae), fmtNum(wuo.online_causal.pooled_rmse), fmtNum(wuo.online_causal.pooled_pearson), fmtNum(wuo.online_causal.clip_mae), fmtNum(wuo.online_causal.clip_pearson), '40/8/48'],
      ['本方案 · Ours (~140K)', '实时在线', fmtNum(oo.online_causal.subject_macro_mae), fmtNum(oo.online_causal.pooled_rmse), fmtNum(oo.online_causal.pooled_pearson), fmtNum(oo.online_causal.clip_mae), fmtNum(oo.online_causal.clip_pearson), { text: fmtPctDrop(oo.online_causal.subject_macro_mae, wuo.online_causal.subject_macro_mae), cls: 'good-cell' }],
      ['WSST-UNet (Multi-E6 · 3.74M)', '标准离线', fmtNum(wuo.offline_std.subject_macro_mae), fmtNum(wuo.offline_std.pooled_rmse), fmtNum(wuo.offline_std.pooled_pearson), fmtNum(wuo.offline_std.clip_mae), fmtNum(wuo.offline_std.clip_pearson), '47/1/48'],
      ['本方案 · Ours (~140K)', '标准离线', fmtNum(oo.offline_std.subject_macro_mae), fmtNum(oo.offline_std.pooled_rmse), fmtNum(oo.offline_std.pooled_pearson), fmtNum(oo.offline_std.clip_mae), fmtNum(oo.offline_std.clip_pearson), { text: fmtPctDrop(oo.offline_std.subject_macro_mae, wuo.offline_std.subject_macro_mae), cls: 'good-cell' }],
      ['WSST-UNet (Multi-E6 · 3.74M)', '高精离线', fmtNum(wuo.offline_high.subject_macro_mae), fmtNum(wuo.offline_high.pooled_rmse), fmtNum(wuo.offline_high.pooled_pearson), fmtNum(wuo.offline_high.clip_mae), fmtNum(wuo.offline_high.clip_pearson), '43/5/48'],
      ['本方案 · Ours (48人全量 · ~140K)', '高精离线', fmtNum(oo.offline_high.subject_macro_mae), fmtNum(oo.offline_high.pooled_rmse), fmtNum(oo.offline_high.pooled_pearson), fmtNum(oo.offline_high.clip_mae), fmtNum(oo.offline_high.clip_pearson), { text: fmtPctDrop(oo.offline_high.subject_macro_mae, wuo.offline_high.subject_macro_mae), cls: 'good-cell' }],
      ['★ 本方案 (47人剔除 S48) vs WSST', '高精离线', `${m48.ex_s48_47.ours_offline.subject_macro_mae.toFixed(4)} vs ${m48.ex_s48_47.wsst_offline.subject_macro_mae.toFixed(4)}`, '—', '—', `${m48.ex_s48_47.ours_offline.clip_mae.toFixed(4)} vs ${m48.ex_s48_47.wsst_offline.clip_mae.toFixed(4)}`, '—', { text: fmtPctDrop(m48.ex_s48_47.ours_offline.subject_macro_mae, m48.ex_s48_47.wsst_offline.subject_macro_mae), cls: 'good-cell' }],
    ];
    const tbl1 = buildHtmlTable(
      ['评测系统', '模式', '1-Hz Macro MAE', '1-Hz RMSE', '1-Hz r', 'Clip MAE', 'Clip r', '胜负 / 降幅'],
      rows,
      ['wsst-row', '', 'wsst-row', 'highlight-row', 'wsst-row', '', 'wsst-row', 'highlight-row', 'highlight-row']
    );
    const spotRows = m48.spotlight.map(sp => [
      sp.subject_id, `${sp.n_clips} 段 / ${sp.n_seconds}s`,
      `${sp.ours_on_1hz.toFixed(4)} / ${sp.ours_on_clip.toFixed(4)}`,
      `${sp.wsst_on_1hz.toFixed(4)} / ${sp.wsst_on_clip.toFixed(4)}`,
      `${sp.ours_off_1hz.toFixed(4)} / ${sp.ours_off_clip.toFixed(4)}`,
      `${sp.wsst_off_1hz.toFixed(4)} / ${sp.wsst_off_clip.toFixed(4)}`,
      { text: fmtPctDrop(sp.ours_off_1hz, sp.wsst_off_1hz), cls: sp.ours_off_1hz < sp.wsst_off_1hz ? 'good-cell' : '' },
    ]);
    const hSpot = document.createElement('h4');
    hSpot.textContent = '新增 / 合并 7 位被试逐人对照明细';
    hSpot.style.margin = '14px 0 6px';
    const tbl2 = buildHtmlTable(
      ['被试 ID', '规模', '本方案在线 (1Hz/Clip)', 'WSST 在线 (1Hz/Clip)', '本方案离线 (1Hz/Clip)', 'WSST 离线 (1Hz/Clip)', '离线 1-Hz 降幅'],
      spotRows
    );
    $('cross-table-wrap').replaceChildren(tbl1, hSpot, tbl2);

    text('cross-subchart-title', 'merged48 全队列被试逐人 MAE 对比（本方案柱条 vs. WSST-UNet 红点）');
    [[false, '显示全部 48 人'], [true, '剔除 S48 (47 人放大视图)']].forEach(([flag, lb]) => {
      const b = document.createElement('button');
      b.textContent = lb;
      if (state.crossM48ExS48 === flag) b.className = 'active';
      b.onclick = () => {
        state.crossM48ExS48 = flag;
        subCtrls.querySelectorAll('button').forEach(x => x.classList.toggle('active', x === b));
        renderCrossSubchart();
      };
      subCtrls.append(b);
    });
  } else if (tabKey === 'pixexpo44') {
    const px = cd.pixexpo44;
    renderCrossKpis([
      { label: '本方案 PixExpo44 (E=1) 离线', val: '1.6730 / 0.5998', sub: '1-Hz / Clip MAE · 仅落后物理六曝光 7.7%', hi: true },
      { label: 'vs WSST-UNet (PixExpo)', val: '−44.3% / −63.9%', sub: '3.0050 / 1.6593 → 1.6730 / 0.5998 (44/44 全员完胜!)', hi: true },
      { label: 'Multi-E6 vs PixExpo (本方案)', val: '−0.1197 BPM', sub: 'p = 0.0024 (32/44 胜)；在线 p = 0.0004 (−0.1469)' },
      { label: 'PixExpo vs 单曝光 (本方案)', val: '−0.6173 BPM', sub: '空间复用相比固定单曝光立降 27.0% (p < 0.0001)' },
    ]);
    insightEl.innerHTML = '<strong>多曝光硬件与轻量化算法的协同收益：</strong>在单流空间复用曝光（<code>PixExpo44</code>）输入下，本方案已达 <strong>1.6730 / 0.5998 BPM</strong>，将百万参数 <code>WSST-UNet (3.0050)</code> 与 <code>WSST-TransUNet (3.0905)</code> 误差压低近一半（<strong>44/44 位被试无一例外完胜</strong>）；进一步升级为物理独立 6 曝光（<code>Multi-E6</code>）后，44 人配对评测再获统计学显著提升（离线 <code>p=0.0024</code>、在线 <code>p=0.0004</code>），在复杂车舱队列 B 优势更显著（<code>1.4271</code> vs <code>1.6457 BPM</code>，再降 <code>13.3%</code>），为不同成本档位硬件选型提供清晰数据支撑。';
    text('cross-table-title', '完整 3 采集方式 × 3 深度架构 44 人总矩阵（5,619 公共对齐窗 · 高精离线模式）');
    const mRows = px.matrix_3x3.map(r => [
      r.arch, r.params,
      `${r.e3[0].toFixed(4)} / ${r.e3[1].toFixed(4)}`,
      `${r.pix[0].toFixed(4)} / ${r.pix[1].toFixed(4)}`,
      `${r.multi[0].toFixed(4)} / ${r.multi[1].toFixed(4)}`,
      { text: fmtPctDrop(r.multi[0], r.e3[0]), cls: 'good-cell' },
    ]);
    $('cross-table-wrap').replaceChildren(buildHtmlTable(
      ['评测架构', '参数量', 'Single-e3 (E=1 · 1Hz/Clip)', 'PixExpo44 (E=1 · 1Hz/Clip)', 'Multi-E6 (E=6 · 1Hz/Clip)', 'Multi vs 单曝光降幅'],
      mRows,
      ['wsst-row', 'wsst-row', 'highlight-row']
    ));
    text('cross-subchart-title', '3 采集方式 × 3 架构对比可视化（固定单曝光 → 空间复用 → 物理六曝光）');
  } else if (tabKey === 'merged44_fixed3') {
    const e3 = cd.merged44_fixed3;
    renderCrossKpis([
      { label: '本方案固定单曝光离线', val: '2.3005 / 1.1886', sub: '1-Hz / Clip MAE · Clip r = 0.9606', hi: true },
      { label: 'vs WSST-UNet (Single-e3)', val: '−44.4% / −53.8%', sub: '4.1364 / 2.5701 → 2.3005 / 1.1886 (43/44 胜)', hi: true },
      { label: 'vs WSST-TransUNet (e3)', val: '−45.6% / −56.4%', sub: '4.2305 / 2.7239 → 2.3005 / 1.1886 (43/44 胜)' },
      { label: '单窗独立基准对比', val: '3.6180 vs 5.1005', sub: '无时序追踪的单窗评测仍大幅领先 29.1%' },
    ]);
    insightEl.innerHTML = '<strong>严格同流单曝光（E=1）控制变量实验：</strong>完全关闭多曝光通道、所有模型仅接收完全相同的固定单曝光视频流（44 人 / 118 段 / 45,600 秒）。本方案依然以 <strong>~140K 参数</strong>将 <code>WSST-UNet (3.74M)</code> 的 1-Hz MAE 压低 <code>1.8359 BPM (−44.4%)</code>、Clip MAE 压低 <code>1.3815 BPM (−53.8%)</code>，直接证明了算法底座本身的领先性。';
    text('cross-table-title', '固定单曝光 (E=1 · 44 人 / 45,600s) 严苛同流头对头表');
    const rows = [
      ['WSST-TransUNet (e3)', '2.38M', '单窗独立', fmtNum(e3.wsst_transunet_e3.single_win.subject_macro_mae), fmtNum(e3.wsst_transunet_e3.single_win.pooled_rmse), fmtNum(e3.wsst_transunet_e3.single_win.pooled_pearson), fmtNum(e3.wsst_transunet_e3.single_win.clip_mae), fmtNum(e3.wsst_transunet_e3.single_win.clip_pearson)],
      ['WSST-UNet (e3)', '3.74M', '单窗独立', fmtNum(e3.wsst_unet_e3.single_win.subject_macro_mae), fmtNum(e3.wsst_unet_e3.single_win.pooled_rmse), fmtNum(e3.wsst_unet_e3.single_win.pooled_pearson), fmtNum(e3.wsst_unet_e3.single_win.clip_mae), fmtNum(e3.wsst_unet_e3.single_win.clip_pearson)],
      ['本方案 · Ours (e3)', '~140K', '单窗独立', fmtNum(e3.ours_e3.single_win.subject_macro_mae), fmtNum(e3.ours_e3.single_win.pooled_rmse), fmtNum(e3.ours_e3.single_win.pooled_pearson), fmtNum(e3.ours_e3.single_win.clip_mae), fmtNum(e3.ours_e3.single_win.clip_pearson)],
      ['WSST-UNet (e3)', '3.74M', '实时在线', fmtNum(e3.wsst_unet_e3.online_causal.subject_macro_mae), fmtNum(e3.wsst_unet_e3.online_causal.pooled_rmse), fmtNum(e3.wsst_unet_e3.online_causal.pooled_pearson), fmtNum(e3.wsst_unet_e3.online_causal.clip_mae), fmtNum(e3.wsst_unet_e3.online_causal.clip_pearson)],
      ['本方案 · Ours (e3)', '~140K', '实时在线', fmtNum(e3.ours_e3.online_causal.subject_macro_mae), fmtNum(e3.ours_e3.online_causal.pooled_rmse), fmtNum(e3.ours_e3.online_causal.pooled_pearson), fmtNum(e3.ours_e3.online_causal.clip_mae), fmtNum(e3.ours_e3.online_causal.clip_pearson)],
      ['WSST-TransUNet (e3)', '2.38M', '高精离线', fmtNum(e3.wsst_transunet_e3.offline_high.subject_macro_mae), fmtNum(e3.wsst_transunet_e3.offline_high.pooled_rmse), fmtNum(e3.wsst_transunet_e3.offline_high.pooled_pearson), fmtNum(e3.wsst_transunet_e3.offline_high.clip_mae), fmtNum(e3.wsst_transunet_e3.offline_high.clip_pearson)],
      ['WSST-UNet (e3)', '3.74M', '高精离线', fmtNum(e3.wsst_unet_e3.offline_high.subject_macro_mae), fmtNum(e3.wsst_unet_e3.offline_high.pooled_rmse), fmtNum(e3.wsst_unet_e3.offline_high.pooled_pearson), fmtNum(e3.wsst_unet_e3.offline_high.clip_mae), fmtNum(e3.wsst_unet_e3.offline_high.clip_pearson)],
      ['本方案 · Ours (e3 最优)', '~140K', '高精离线', fmtNum(e3.ours_e3.offline_high.subject_macro_mae), fmtNum(e3.ours_e3.offline_high.pooled_rmse), fmtNum(e3.ours_e3.offline_high.pooled_pearson), fmtNum(e3.ours_e3.offline_high.clip_mae), fmtNum(e3.ours_e3.offline_high.clip_pearson)],
    ];
    $('cross-table-wrap').replaceChildren(buildHtmlTable(
      ['评测架构', '参数量', '评估模式', '1-Hz Macro MAE', '1-Hz RMSE', '1-Hz r', 'Clip MAE', 'Clip r'],
      rows,
      ['wsst-row', 'wsst-row', '', 'wsst-row', 'highlight-row', 'wsst-row', 'wsst-row', 'highlight-row']
    ));
    text('cross-subchart-title', 'Single-e3 (E=1) 各评估模式误差对比');
  } else if (tabKey === 'ubfc') {
    const ub = cd.ubfc;
    renderCrossKpis([
      { label: '本方案实时在线 1-Hz / Clip', val: '2.9250 / 1.6653', sub: '1-Hz r = 0.9522 · 显著胜 WSST-UNet (p=0.017)', hi: true },
      { label: 'WSST-UNet 复现离线', val: '3.0877 / 1.6637', sub: '验证对比基线在公开标准库上的复现保真度' },
      { label: 'WSST-TransUNet 复现', val: '3.3857 / 1.6629', sub: '在线 3.5709，本方案在线领先 18.1% (p=0.002)' },
      { label: '数据集规模与参数比', val: '42 人 · 2,576s', sub: '干净室内单曝光，本方案参数量仅占 WSST-UNet 3.8%' },
    ]);
    insightEl.innerHTML = '<strong>公开标准库基线公平性验证：</strong>在室内单曝光公开库 <code>UBFC-rPPG (42 人)</code> 上，对比基线 <code>WSST-UNet</code> 表现稳健（离线 <code>3.0877 / 1.6637 BPM</code>，Clip <code>r=0.9878</code>），证实对比实验严格公平；即便在低干扰室内场景下，本方案在<strong>严格无未来延迟的实时在线模式</strong>下依然显著胜出（<code>2.9250</code> vs <code>3.2853 / 3.5709 BPM</code>）。';
    text('cross-table-title', 'UBFC-rPPG (42 人 / 2,576s) 公开库在线与离线对照');
    const rows = [
      ['WSST-UNet (复现)', '3.74M', '实时在线', fmtNum(ub.wsst_unet.online_causal.subject_macro_mae), fmtNum(ub.wsst_unet.online_causal.pooled_rmse), fmtNum(ub.wsst_unet.online_causal.pooled_pearson), fmtNum(ub.wsst_unet.online_causal.clip_mae), fmtNum(ub.wsst_unet.online_causal.clip_pearson)],
      ['WSST-UNet (复现)', '3.74M', '高精离线', fmtNum(ub.wsst_unet.offline_high.subject_macro_mae), fmtNum(ub.wsst_unet.offline_high.pooled_rmse), fmtNum(ub.wsst_unet.offline_high.pooled_pearson), fmtNum(ub.wsst_unet.offline_high.clip_mae), fmtNum(ub.wsst_unet.offline_high.clip_pearson)],
      ['WSST-TransUNet (复现)', '2.38M', '实时在线', fmtNum(ub.wsst_transunet.online_causal.subject_macro_mae), fmtNum(ub.wsst_transunet.online_causal.pooled_rmse), fmtNum(ub.wsst_transunet.online_causal.pooled_pearson), fmtNum(ub.wsst_transunet.online_causal.clip_mae), fmtNum(ub.wsst_transunet.online_causal.clip_pearson)],
      ['WSST-TransUNet (复现)', '2.38M', '高精离线', fmtNum(ub.wsst_transunet.offline_high.subject_macro_mae), fmtNum(ub.wsst_transunet.offline_high.pooled_rmse), fmtNum(ub.wsst_transunet.offline_high.pooled_pearson), fmtNum(ub.wsst_transunet.offline_high.clip_mae), fmtNum(ub.wsst_transunet.offline_high.clip_pearson)],
      ['本方案 · Ours', '~140K', '实时在线', fmtNum(ub.ours.online_causal.subject_macro_mae), fmtNum(ub.ours.online_causal.pooled_rmse), fmtNum(ub.ours.online_causal.pooled_pearson), fmtNum(ub.ours.online_causal.clip_mae), fmtNum(ub.ours.online_causal.clip_pearson)],
      ['本方案 · Ours', '~140K', '高精离线', fmtNum(ub.ours.offline_high.subject_macro_mae), fmtNum(ub.ours.offline_high.pooled_rmse), fmtNum(ub.ours.offline_high.pooled_pearson), fmtNum(ub.ours.offline_high.clip_mae), fmtNum(ub.ours.offline_high.clip_pearson)],
    ];
    $('cross-table-wrap').replaceChildren(buildHtmlTable(
      ['评测架构', '参数量', '评估模式', '1-Hz Macro MAE', '1-Hz RMSE', '1-Hz r', 'Clip MAE', 'Clip r'],
      rows,
      ['wsst-row', 'wsst-row', 'wsst-row', 'wsst-row', 'highlight-row', 'highlight-row']
    ));
    text('cross-subchart-title', 'UBFC-rPPG 实时在线与高精离线 MAE 对比');
  } else if (tabKey === 'vipl') {
    const vp = cd.vipl;
    const o = vp.ours_oof;
    const q = vp.clip_quantiles;
    renderCrossKpis([
      { label: '高精离线 Clip MAE', val: `${o.offline_high.clip_mae.toFixed(4)} BPM`, sub: `RMSE ${o.offline_high.clip_rmse.toFixed(4)} · Clip r = ${o.offline_high.clip_pearson.toFixed(4)}`, hi: true },
      { label: '实时在线 Clip MAE', val: `${o.online_causal.clip_mae.toFixed(4)} BPM`, sub: `1-Hz MAE ${o.online_causal.subject_macro_mae.toFixed(4)} · Clip r = ${o.online_causal.clip_pearson.toFixed(4)}`, hi: true },
      { label: '高精准命中比例 (2,373段)', val: `${q.ours_offline_high.pct_under_5bpm.toFixed(1)}% < 5 BPM`, sub: `${q.ours_offline_high.pct_under_3bpm.toFixed(1)}% < 3 BPM · 中位误差 p50 = ${q.ours_offline_high.p50.toFixed(3)} BPM` },
      { label: '大规模公开基准覆盖', val: '107 人 / 64,528s', sub: '全部 9 场景 × 3 相机，与多曝光库共用单套 ~140K 架构' },
    ]);
    insightEl.innerHTML = '<strong>大规模多相机公开库泛化能力：</strong>在包含 <code>107</code> 名被试、<code>2,373</code> 段复杂压缩与多变光照/运动视频的 <code>VIPL-HR</code> 上，本方案零改超参即达成高精离线 Clip MAE <strong>4.6483 BPM</strong>（中位误差 <code>2.612 BPM</code>，最佳 90% 视频均值仅 <code>3.081 BPM</code>），验证了跨相机、跨场景的稳定工程泛化表现。';
    text('cross-table-title', 'VIPL-HR (107 人 / 2,373 段) 本方案全模式五折评测成绩与误差分位数');
    const rows = [
      ['本方案 · Ours', '单窗独立', fmtNum(o.single_win.subject_macro_mae), fmtNum(o.single_win.pooled_rmse), fmtNum(o.single_win.pooled_pearson), fmtNum(o.single_win.clip_mae), fmtNum(o.single_win.clip_rmse), fmtNum(o.single_win.clip_pearson), '—', '—'],
      ['本方案 · Ours', '零缓冲逐秒', fmtNum(o.online_zero_buf.subject_macro_mae), fmtNum(o.online_zero_buf.pooled_rmse), fmtNum(o.online_zero_buf.pooled_pearson), fmtNum(o.online_zero_buf.clip_mae), fmtNum(o.online_zero_buf.clip_rmse), fmtNum(o.online_zero_buf.clip_pearson), '—', '—'],
      ['本方案 · Ours (实时在线)', '实时在线', fmtNum(o.online_causal.subject_macro_mae), fmtNum(o.online_causal.pooled_rmse), fmtNum(o.online_causal.pooled_pearson), fmtNum(o.online_causal.clip_mae), fmtNum(o.online_causal.clip_rmse), fmtNum(o.online_causal.clip_pearson), fmtNum(q.ours_online.p50, 3), `${q.ours_online.pct_under_5bpm.toFixed(1)}% / ${q.ours_online.pct_under_3bpm.toFixed(1)}%`],
      ['本方案 · Ours (标准离线)', '标准离线', fmtNum(o.offline_std.subject_macro_mae), fmtNum(o.offline_std.pooled_rmse), fmtNum(o.offline_std.pooled_pearson), fmtNum(o.offline_std.clip_mae), fmtNum(o.offline_std.clip_rmse), fmtNum(o.offline_std.clip_pearson), fmtNum(q.ours_offline_std.p50, 3), `${q.ours_offline_std.pct_under_5bpm.toFixed(1)}% / ${q.ours_offline_std.pct_under_3bpm.toFixed(1)}%`],
      ['本方案 · Ours (高精离线)', '高精离线', fmtNum(o.offline_high.subject_macro_mae), fmtNum(o.offline_high.pooled_rmse), fmtNum(o.offline_high.pooled_pearson), fmtNum(o.offline_high.clip_mae), fmtNum(o.offline_high.clip_rmse), fmtNum(o.offline_high.clip_pearson), fmtNum(q.ours_offline_high.p50, 3), `${q.ours_offline_high.pct_under_5bpm.toFixed(1)}% / ${q.ours_offline_high.pct_under_3bpm.toFixed(1)}%`],
    ];
    $('cross-table-wrap').replaceChildren(buildHtmlTable(
      ['评测系统', '评估模式', '1-Hz Macro MAE', '1-Hz RMSE', '1-Hz r', 'Clip MAE', 'Clip RMSE', 'Clip r', '中位 p50', '<5 / <3 BPM'],
      rows,
      ['', '', 'highlight-row', '', 'highlight-row']
    ));
    text('cross-subchart-title', 'VIPL-HR 分场景 / 分相机与心率区间误差拆解（本方案）');
    [['strata', '9 场景 & 3 相机 Clip MAE'], ['bins', '6 个真值心率区间 MAE']].forEach(([m, lb]) => {
      const b = document.createElement('button');
      b.textContent = lb;
      if (state.crossViplMode === m) b.className = 'active';
      b.onclick = () => {
        state.crossViplMode = m;
        subCtrls.querySelectorAll('button').forEach(x => x.classList.toggle('active', x === b));
        renderCrossSubchart();
      };
      subCtrls.append(b);
    });
  }

  renderCrossSubchart();

  const clipBox = $('cross-clip-box');
  if (cd[tabKey]?.js_path) {
    clipBox.hidden = false;
    try {
      const bundle = await ensureCrossBundle(tabKey);
      if (state.crossTab !== tabKey || !bundle) return;
      populateCrossClipFilters(bundle, false);
      const preferredClip = tabKey === 'physdrive'
        ? (bundle.clips.find(c => c.name === 'AFZ3__BS')?.id || null)
        : null;
      populateCrossClipSelect(bundle, preferredClip);
      drawCrossClipChart();
    } catch (err) {
      text('cross-clip-badge', '轨迹数据载入失败');
      text('cross-clip-readout', String(err.message || err));
    }
  } else {
    clipBox.hidden = true;
  }
}

// ---------------------------------------------------------------------------
// Weights Table, Top Metrics, Main Render
// ---------------------------------------------------------------------------
function renderWeights() {
  const r = state.record, s = state.position, tbody = $('weights').querySelector('tbody'), rows = [];
  const values = r.exposure[s].map((weights, roi) => weights.map(v => state.mode === 'joint' ? v * r.roi[s][roi] : v));
  const max = Math.max(...values.flat()) || 1;
  for (let roi = 0; roi < 14; roi++) {
    const row = document.createElement('tr');
    row.dataset.roi = roi;
    row.tabIndex = 0;
    if (roi === state.roi) row.className = 'selected';
    const label = document.createElement('td'), num = document.createElement('span');
    num.className = 'roi-number';
    num.textContent = 'R' + String(roi).padStart(2, '0');
    label.append(num, document.createTextNode(state.overview.roi_names[roi]));
    row.append(label);
    values[roi].forEach((v, e) => {
      const td = document.createElement('td'), strength = v / max;
      td.className = 'weight';
      td.dataset.exposure = e;
      td.textContent = v.toFixed(3);
      td.style.background = 'rgb(' + [241 - 204 * strength, 247 - 124 * strength, 251 - 74 * strength].map(Math.round).join(',') + ')';
      td.style.color = strength > 0.6 ? 'white' : INK;
      row.append(td);
    });
    const beta = document.createElement('td');
    beta.textContent = r.roi[s][roi].toFixed(3);
    row.append(beta);
    row.onclick = () => selectROI(roi);
    row.onkeydown = ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); selectROI(roi); } };
    rows.push(row);
  }
  tbody.replaceChildren(...rows);
  text('weight-description', state.mode === 'joint'
    ? '全脸联合权重：整个 14×6 矩阵全部 84 个区域-曝光单元贡献占比之和等于 1。'
    : '每个面部区域的 6 档曝光分配权重之和为 1，失效过曝或欠曝档位自动归零；点击任意一行切换区域。');
}

function renderTopMetrics() {
  const pm = state.overview.oof_protocols[state.proto];
  const wu = state.overview.merged44_wsst?.wsst_unet_e6?.[state.proto];
  const wt = state.overview.merged44_wsst?.wsst_transunet_e6?.[state.proto];

  const setCard = (id, mainText, pillText) => {
    const node = $(id);
    node.replaceChildren(document.createTextNode(mainText));
    if (pillText) {
      const pill = document.createElement('span');
      pill.className = 'delta-pill';
      pill.textContent = pillText;
      node.append(pill);
    }
  };

  text('metric-clip-mae-label', `10s 窗 Clip MAE（${pm.n_win10s.toLocaleString()} 窗）`);
  const wsst10 = wu?.win10s_mae;
  setCard('metric-clip-mae', pm.win10s_mae.toFixed(4), wsst10 ? `vs WSST ${fmtPctDrop(pm.win10s_mae, wsst10)}` : null);
  text('metric-clip-mae-sub', `BPM · 整段 118 录像 Clip MAE ${pm.clip_mae.toFixed(4)}（WSST-UNet ${fmtNum(wu?.clip_mae)} · TransUNet ${fmtNum(wt?.clip_mae)}）`);

  $('metric-clip-r').replaceChildren(
    document.createTextNode(pm.win10s_pearson.toFixed(4)),
    Object.assign(document.createElement('em'), { textContent: ` / ${pm.win10s_rmse.toFixed(4)}` })
  );
  text('metric-clip-r-sub', `10s 窗 Pearson r / RMSE · 整段 Clip r = ${pm.clip_pearson.toFixed(4)}（WSST-UNet ${fmtNum(wu?.clip_pearson)}）`);

  const dWsst = wu ? (pm.subject_macro_mae - wu.subject_macro_mae) : null;
  setCard('metric-1hz-mae', pm.subject_macro_mae.toFixed(4), wu ? `vs WSST ${fmtPctDrop(pm.subject_macro_mae, wu.subject_macro_mae)}` : null);
  text('metric-1hz-mae-sub', `BPM · 44 人等权均值（WSST-UNet ${fmtNum(wu?.subject_macro_mae)}${dWsst != null ? ` · 降幅 ${dWsst >= 0 ? '+' : ''}${dWsst.toFixed(4)}` : ''}）`);

  $('metric-1hz-r').replaceChildren(
    document.createTextNode(pm.pooled_pearson.toFixed(4)),
    Object.assign(document.createElement('em'), { textContent: ' · ~140K' })
  );
  text('metric-1hz-r-sub', `1-Hz Pooled r（RMSE ${pm.pooled_rmse.toFixed(3)}）· 参数较 WSST-UNet (3.74M) 轻量 26×`);

  text('active-proto-badge', `严格外层测试 · 44 人多曝光主库 (E=6) · ${PROTO_LABELS[state.proto]}`);
}

function render() {
  if (!state.record) return;
  const r = state.record, s = state.position, second = s % 8;
  const pred = currentPredSeries();
  const pm = r.protocol_metrics[state.proto];
  const wuSeries = r.wsst_unet?.[state.proto];
  const wuMet = r.wsst_metrics?.wsst_unet?.[state.proto];
  const err = pred[s] - r.label[s];

  $('time').max = r.time.length - 1;
  $('time').value = s;
  $('roi-select').value = state.roi;
  text('clock', currentTime() + ' 秒');
  text('routing-clock', `${currentTime()} 秒 · 窗内第 ${second + 1} 秒`);

  let ptText = `当前 ${currentTime()} 秒：参考真值 ${r.label[s].toFixed(2)} BPM | 本方案 (${PROTO_LABELS[state.proto]}) ${pred[s].toFixed(2)} BPM（误差 ${err >= 0 ? '+' : ''}${err.toFixed(2)}）`;
  if (wuSeries && Number.isFinite(wuSeries[s])) {
    const we = wuSeries[s] - r.label[s];
    ptText += ` | WSST-UNet ${wuSeries[s].toFixed(2)}（误差 ${we >= 0 ? '+' : ''}${we.toFixed(2)}）`;
  }
  text('point-info', ptText);

  text('record-info',
    `${r.id} · ${r.name}（${r.cohort === 'original24' ? '队列 A' : '队列 B'}）· 测试折 ${r.fold} · ${r.time.length} 秒 · ` +
    `本方案 [${PROTO_LABELS[state.proto]}]：10s窗 ${pm.win10s_mae.toFixed(3)} / 整段 ${pm.clip_abs_err.toFixed(3)} / 1Hz ${pm.mae.toFixed(3)} BPM` +
    (wuMet ? ` ｜ 对比 WSST-UNet (E=6)：10s窗 ${fmtNum(wuMet.win10s_mae, 3)} / 整段 ${fmtNum(wuMet.clip_abs_err, 3)} / 1Hz ${fmtNum(wuMet.mae, 3)} BPM` : '')
  );

  text('roi-title', `R${String(state.roi).padStart(2, '0')} ${state.overview.roi_names[state.roi]} · 六曝光动态权重随时间变化`);
  const local = r.exposure[s][state.roi], best = argmax(local);
  const active = local.filter(v => v > 1e-4).length, overall = contribution();
  text('roi-point-info',
    `当前区域：E${best + 1} 权重最高（${local[best].toFixed(3)}），有效激活 ${active}/6 档曝光；该区域空间占比 = ${r.roi[s][state.roi].toFixed(3)}。` +
    `当前秒全脸总体分配最高的是 E${argmax(overall) + 1}（${Math.max(...overall).toFixed(3)}）。`
  );

  renderWeights();
  drawCharts();

  try {
    if (location.protocol !== 'file:') {
      const url = new URL(location.href);
      url.searchParams.set('record', r.id);
      url.searchParams.set('t', currentTime());
      url.searchParams.set('roi', state.roi);
      url.searchParams.set('proto', state.proto);
      history.replaceState(null, '', url);
    }
  } catch (_) {}
}

function setPosition(value) {
  if (state.loading || !state.record) return;
  state.position = Math.max(0, Math.min(Number(value), state.record.time.length - 1));
  render();
}
function selectROI(value) {
  state.roi = Math.max(0, Math.min(Number(value), 13));
  render();
}

function fillSubjects(cohort, keepSubject) {
  const recs = state.overview.records.filter(r => cohort === 'all' || r.cohort === cohort);
  const subjects = [...new Set(recs.map(r => r.subject))].sort((a, b) => a.localeCompare(b));
  const labelAll = cohort === 'all' ? `全部 (${subjects.length} 人)` : `${cohort === 'original24' ? '队列 A' : '队列 B'} (${subjects.length} 人)`;
  $('subject').replaceChildren(option('all', labelAll), ...subjects.map(s => option(s, s)));
  $('subject').value = (keepSubject && (keepSubject === 'all' || subjects.includes(keepSubject))) ? keepSubject : 'all';
}

function fillRecords(subject, targetId) {
  let recs = state.overview.records.filter(r =>
    (state.cohort === 'all' || r.cohort === state.cohort) &&
    (subject === 'all' || r.subject === subject)
  );
  const p = state.proto;
  if (state.sort === 'gain_wsst') {
    recs = [...recs].sort((a, b) => ((a.protocol_mae[p] - (a.wsst_unet_mae?.[p] ?? a.protocol_mae[p])) - (b.protocol_mae[p] - (b.wsst_unet_mae?.[p] ?? b.protocol_mae[p]))));
  } else if (state.sort === 'win10s_asc') {
    recs = [...recs].sort((a, b) => a.protocol_win10s_mae[p] - b.protocol_win10s_mae[p]);
  } else if (state.sort === 'win10s_desc') {
    recs = [...recs].sort((a, b) => b.protocol_win10s_mae[p] - a.protocol_win10s_mae[p]);
  } else if (state.sort === 'clip_asc') {
    recs = [...recs].sort((a, b) => a.protocol_clip_err[p] - b.protocol_clip_err[p]);
  } else if (state.sort === 'clip_desc') {
    recs = [...recs].sort((a, b) => b.protocol_clip_err[p] - a.protocol_clip_err[p]);
  }
  $('record').replaceChildren(...recs.map(r => {
    const wuM = r.wsst_unet_mae?.[p];
    const extra = wuM != null ? ` (WSST ${wuM.toFixed(2)})` : '';
    return option(
      r.id,
      `${r.id} · ${r.name} · ${r.n_seconds}s · 本方案 1Hz ${r.protocol_mae[p].toFixed(2)}${extra} / 整段 ${r.protocol_clip_err[p].toFixed(2)}`
    );
  }));
  if (targetId && recs.some(r => r.id === targetId)) $('record').value = targetId;
}

async function loadRecord(id, requestedTime = 0) {
  stop();
  const token = ++requestNumber;
  const meta = state.overview.records.find(r => r.id === id);
  if (!meta) throw Error('找不到录像 ' + id);
  state.loading = true;
  controls(false);
  $('error').hidden = true;
  $('record-info').classList.add('loading');
  text('record-info', '正在载入 ' + meta.name + '…');
  try {
    let record = recordCache.get(id);
    if (!record) {
      record = await loadScriptData(meta.js_path, pendingRecords, id);
    }
    if (token !== requestNumber) return;
    state.record = record;
    state.position = nearest(record.time, requestedTime);
    state.loading = false;
    $('record').value = id;
    $('record-info').classList.remove('loading');
    controls(true);
    render();
  } catch (error) {
    if (token === requestNumber) {
      state.loading = false;
      showError(error);
      controls(true);
    }
  }
}

function setProtocol(proto) {
  if (!PROTO_LABELS[proto]) return;
  state.proto = proto;
  document.querySelectorAll('[data-proto]').forEach(btn => {
    const active = btn.dataset.proto === proto;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', String(active));
  });
  renderTopMetrics();
  fillRecords($('subject').value, state.record?.id);
  render();
}

// ---------------------------------------------------------------------------
// Tables (Latest Ours vs WSST ONLY)
// ---------------------------------------------------------------------------
function populateTables(ov) {
  const mw = ov.merged44_wsst;
  const progRows = [
    ['WSST-TransUNet (Single-e3)', 'E=1 · 2.38M', '高精离线', mw.wsst_transunet_e3.offline_high, 'wsst-row'],
    ['WSST-UNet (Single-e3)', 'E=1 · 3.74M', '高精离线', mw.wsst_unet_e3.offline_high, 'wsst-row'],
    ['WSST-TransUNet (Multi-E6)', 'E=6 · 2.38M', '实时在线', mw.wsst_transunet_e6.online_causal, 'wsst-row'],
    ['WSST-UNet (Multi-E6)', 'E=6 · 3.74M', '实时在线', mw.wsst_unet_e6.online_causal, 'wsst-row'],
    ['WSST-TransUNet (Multi-E6)', 'E=6 · 2.38M', '高精离线', mw.wsst_transunet_e6.offline_high, 'wsst-row'],
    ['WSST-UNet (Multi-E6)', 'E=6 · 3.74M', '高精离线', mw.wsst_unet_e6.offline_high, 'wsst-row'],
    ['本方案 · Ours', 'E=6 · ~140K', '单窗独立', ov.oof_protocols.single_win, ''],
    ['本方案 · Ours', 'E=6 · ~140K', '零缓冲逐秒', ov.oof_protocols.online_zero_buf, ''],
    ['本方案 · Ours (在线最优)', 'E=6 · ~140K', '实时在线', ov.oof_protocols.online_causal, 'highlight-row'],
    ['本方案 · Ours', 'E=6 · ~140K', '标准离线', ov.oof_protocols.offline_std, ''],
    ['本方案 · Ours (离线最优)', 'E=6 · ~140K', '高精离线', ov.oof_protocols.offline_high, 'highlight-row'],
  ];
  const tb1 = $('progression-table').querySelector('tbody');
  tb1.replaceChildren(...progRows.map(([sys, sp, pr, m, cls]) => {
    const tr = document.createElement('tr');
    if (cls) tr.className = cls;
    [
      sys, sp, pr,
      fmtNum(m.subject_macro_mae),
      fmtNum(m.pooled_mae),
      fmtNum(m.pooled_rmse),
      fmtNum(m.pooled_pearson),
      m.high_hr_bias_ge95 != null ? ((m.high_hr_bias_ge95 >= 0 ? '+' : '') + m.high_hr_bias_ge95.toFixed(2)) : '—',
      m.win10s_mae != null ? fmtNum(m.win10s_mae) : '—',
      fmtNum(m.clip_mae),
      fmtNum(m.clip_pearson),
    ].forEach(val => { const td = document.createElement('td'); td.textContent = val; tr.append(td); });
    return tr;
  }));

  const tb3 = $('tmm-master-table').querySelector('tbody');
  tb3.replaceChildren(...ov.grand_ledger.map(b => {
    const tr = document.createElement('tr');
    if (b.key === 'merged44' || b.key === 'merged48' || b.key === 'physdrive') tr.className = 'highlight-row';
    const cells = [
      b.label,
      b.stream,
      `${b.n_subjects}人/${b.n_clips.toLocaleString()}段/${(b.n_seconds / 3600).toFixed(1)}h`,
      `${b.ours_on_1hz.toFixed(3)} / ${b.ours_on_clip.toFixed(3)}`,
      `${b.ours_off_1hz.toFixed(3)} / ${b.ours_off_clip.toFixed(3)}`,
      b.ours_off_r.toFixed(4),
      b.wsst_u_off_1hz != null ? `${b.wsst_u_off_1hz.toFixed(3)} / ${b.wsst_u_off_clip.toFixed(3)}` : '—',
      b.wsst_t_off_1hz != null ? `${b.wsst_t_off_1hz.toFixed(3)} / ${b.wsst_t_off_clip.toFixed(3)}` : '—',
      b.wsst_u_off_1hz != null
        ? { text: `${fmtPctDrop(b.ours_off_1hz, b.wsst_u_off_1hz)} / ${fmtPctDrop(b.ours_off_clip, b.wsst_u_off_clip)}`, cls: b.ours_off_1hz <= b.wsst_u_off_1hz ? 'good-cell' : '' }
        : { text: b.note, cls: 'muted-cell' },
    ];
    cells.forEach(c => {
      const td = document.createElement('td');
      if (typeof c === 'object') { td.textContent = c.text; if (c.cls) td.className = c.cls; }
      else td.textContent = c;
      tr.append(td);
    });
    return tr;
  }));

  const tbW = $('wsst-bootstrap-table').querySelector('tbody');
  tbW.replaceChildren(...ov.all_wsst_bootstraps.map(row => {
    const tr = document.createElement('tr');
    if (row.p_1hz <= 0.0005) tr.className = 'highlight-row';
    [
      row.dataset,
      row.name,
      (row.delta_1hz >= 0 ? '+' : '') + row.delta_1hz.toFixed(4),
      `[${row.ci95_1hz[0].toFixed(4)}, ${row.ci95_1hz[1].toFixed(4)}]`,
      row.p_1hz < 0.0001 ? '< 0.0001' : row.p_1hz.toFixed(4),
      row.wins,
      (row.delta_clip >= 0 ? '+' : '') + row.delta_clip.toFixed(4),
      `[${row.ci95_clip[0].toFixed(4)}, ${row.ci95_clip[1].toFixed(4)}]`,
      row.p_clip < 0.0001 ? '< 0.0001' : row.p_clip.toFixed(4),
    ].forEach(val => { const td = document.createElement('td'); td.textContent = val; tr.append(td); });
    return tr;
  }));
}

// ---------------------------------------------------------------------------
// Clean Downloads (HR trajectories only)
// ---------------------------------------------------------------------------
function download(name, content, type = 'text/plain;charset=utf-8') {
  const link = document.createElement('a');
  const url = URL.createObjectURL(new Blob([content], { type }));
  link.href = url; link.download = name; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function downloadCSV() {
  const r = state.record;
  const header = [
    'time_seconds', 'reference_hr',
    'ours_offline_high', 'ours_offline_std', 'ours_online_causal', 'ours_online_zero_buf', 'ours_single_win',
    'wsst_unet_offline', 'wsst_unet_online',
    'wsst_transunet_offline', 'ours_pixexpo_offline', 'ours_single_e3_offline'
  ];
  const rows = [header.join(',')];
  const f = v => (Number.isFinite(v) ? v.toFixed(3) : '');
  r.time.forEach((t, i) => {
    rows.push([
      t, f(r.label[i]),
      f(r.protocols.offline_high[i]), f(r.protocols.offline_std[i]), f(r.protocols.online_causal[i]),
      f(r.protocols.online_zero_buf[i]), f(r.protocols.single_win[i]),
      f(r.wsst_unet?.offline_high?.[i]), f(r.wsst_unet?.online_causal?.[i]),
      f(r.wsst_transunet?.offline_high?.[i]), f(r.alt_streams?.ours_pixexpo_off?.[i]), f(r.alt_streams?.ours_e3_off?.[i]),
    ].join(','));
  });
  download(`${r.id}_${r.subject}_hr_comparison.csv`, '\ufeff' + rows.join('\n'), 'text/csv;charset=utf-8');
}

// ---------------------------------------------------------------------------
// Event Bindings
// ---------------------------------------------------------------------------
function bind() {
  document.querySelectorAll('[data-proto]').forEach(btn => {
    btn.onclick = () => setProtocol(btn.dataset.proto);
  });
  $('cohort-filter').onchange = () => {
    state.cohort = $('cohort-filter').value;
    fillSubjects(state.cohort, 'all');
    fillRecords('all');
    loadRecord($('record').value);
  };
  $('subject').onchange = () => {
    fillRecords($('subject').value);
    loadRecord($('record').value);
  };
  $('record-sort').onchange = () => {
    state.sort = $('record-sort').value;
    fillRecords($('subject').value, state.record?.id);
  };
  $('record').onchange = () => loadRecord($('record').value);
  $('time').oninput = () => setPosition($('time').value);
  $('previous').onclick = () => setPosition(state.position - 1);
  $('next').onclick = () => setPosition(state.position + 1);
  $('roi-select').onchange = () => selectROI($('roi-select').value);

  ['ov-wsst-unet', 'ov-wsst-trans', 'ov-pixexpo', 'ov-e3', 'ov-online'].forEach(id => {
    if ($(id)) $(id).onchange = () => drawCharts();
  });

  $('play').onclick = () => {
    if (state.timer) { stop(); return; }
    text('play', '暂停');
    state.timer = setInterval(() => {
      if (state.position >= state.record.time.length - 1) { stop(); return; }
      setPosition(state.position + 1);
    }, 650);
  };

  document.querySelectorAll('[data-weight-mode]').forEach(node => {
    node.onclick = () => {
      state.mode = node.dataset.weightMode;
      document.querySelectorAll('[data-weight-mode]').forEach(btn => {
        const sel = btn === node;
        btn.classList.toggle('active', sel);
        btn.setAttribute('aria-pressed', String(sel));
      });
      renderWeights();
    };
  });
  document.querySelectorAll('[data-subj-ref]').forEach(node => {
    node.onclick = () => {
      state.subjRef = node.dataset.subjRef;
      document.querySelectorAll('[data-subj-ref]').forEach(b => {
        const sel = b === node;
        b.classList.toggle('active', sel);
        b.setAttribute('aria-pressed', String(sel));
      });
      drawGlobalClipCharts();
    };
  });

  document.querySelectorAll('[data-cross-metric]').forEach(btn => {
    btn.onclick = () => {
      state.crossMetric = btn.dataset.crossMetric;
      document.querySelectorAll('[data-cross-metric]').forEach(b => {
        const act = b === btn;
        b.classList.toggle('active', act);
        b.setAttribute('aria-pressed', String(act));
      });
      drawCrossSummaryChart();
    };
  });
  document.querySelectorAll('[data-cross-tab]').forEach(btn => {
    btn.onclick = () => renderCrossTab(btn.dataset.crossTab);
  });
  $('cross-summary-chart').onclick = event => {
    const g = geometry['cross-summary-chart'];
    if (!g || !g.hits) return;
    const px = event.clientX - $('cross-summary-chart').getBoundingClientRect().left;
    const hit = g.hits.find(h => px >= h.x0 && px <= h.x1);
    if (hit) {
      const k = hit.group.key === 'merged48_ex_s48' ? 'merged48' : hit.group.key;
      if (k === 'merged44') {
        $('explorer').scrollIntoView({ behavior: 'smooth' });
      } else {
        if (hit.group.key === 'merged48_ex_s48') state.crossM48ExS48 = true;
        renderCrossTab(k);
      }
    }
  };
  $('cross-subchart').onclick = event => {
    const g = geometry['cross-subchart'];
    if (!g || g.mode !== 'm48_subjects') return;
    const px = event.clientX - $('cross-subchart').getBoundingClientRect().left;
    const idx = Math.floor((px - g.L) / g.step);
    if (idx >= 0 && idx < g.rows.length) {
      const subj = g.rows[idx].subject;
      const bundle = state.crossBundles.get('merged48');
      if (bundle) {
        const found = bundle.clips.find(c => c.subject === subj);
        if (found) {
          state.crossFilter = 'all';
          $('cross-clip-filter').value = 'all';
          populateCrossClipSelect(bundle, found.id);
          state.crossClipCursor = null;
          drawCrossClipChart();
          $('cross-clip-box').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
      }
    }
  };
  $('cross-clip-filter').onchange = () => {
    state.crossFilter = $('cross-clip-filter').value;
    const b = state.crossBundles.get(state.crossTab);
    if (b) { populateCrossClipSelect(b); state.crossClipCursor = null; drawCrossClipChart(); }
  };
  $('cross-clip-sort').onchange = () => {
    state.crossSort = $('cross-clip-sort').value;
    const b = state.crossBundles.get(state.crossTab);
    if (b) { populateCrossClipSelect(b, state.crossClipId); drawCrossClipChart(); }
  };
  $('cross-clip-select').onchange = () => {
    state.crossClipId = $('cross-clip-select').value;
    state.crossClipCursor = null;
    drawCrossClipChart();
  };
  document.querySelectorAll('[data-cross-proto]').forEach(btn => {
    btn.onclick = () => {
      state.crossProto = btn.dataset.crossProto;
      document.querySelectorAll('[data-cross-proto]').forEach(b => {
        const act = b === btn;
        b.classList.toggle('active', act);
        b.setAttribute('aria-pressed', String(act));
      });
      drawCrossClipChart();
    };
  });
  $('cross-clip-chart').onclick = event => {
    const g = geometry['cross-clip-chart'];
    if (!g || !g.clipData) return;
    const rect = $('cross-clip-chart').getBoundingClientRect();
    const px = event.clientX - rect.left;
    const t = g.xlo + Math.min(1, Math.max(0, (px - g.L) / (g.w - g.L - g.R))) * (g.xhi - g.xlo);
    state.crossClipCursor = nearest(g.clipData.timeSec, t);
    drawCrossClipChart();
  };
  $('cross-clip-png').onclick = () => {
    const link = document.createElement('a');
    link.download = `${state.crossTab}_${state.crossClipId}_${state.crossProto}.png`;
    link.href = $('cross-clip-chart').toDataURL('image/png');
    link.click();
  };

  for (const id of ['hr-chart', 'route-timeline', 'exposure-chart']) {
    $(id).onclick = event => {
      if (!state.record || state.loading) return;
      const g = geometry[id], rect = $(id).getBoundingClientRect();
      const px = event.clientX - rect.left, py = event.clientY - rect.top;
      if (id === 'route-timeline') state.roi = Math.min(13, Math.max(0, Math.floor((py - g.T) / g.dy)));
      const t = g.xlo + Math.min(1, Math.max(0, (px - g.L) / (g.w - g.L - g.R))) * (g.xhi - g.xlo);
      setPosition(nearest(state.record.time, t));
    };
  }
  $('roi-chart').onclick = event => {
    const g = geometry['roi-chart'];
    if (!g) return;
    const x = event.clientX - $('roi-chart').getBoundingClientRect().left;
    selectROI(Math.floor((x - g.L) / g.step));
  };

  for (const id of ['clip-scatter', 'bland-altman']) {
    $(id).onclick = event => {
      const g = geometry[id];
      if (!g || !g.hits) return;
      const rect = $(id).getBoundingClientRect();
      const px = event.clientX - rect.left, py = event.clientY - rect.top;
      let best = null, bestD2 = 225;
      for (const h of g.hits) {
        const d2 = (h.px - px) ** 2 + (h.py - py) ** 2;
        if (d2 < bestD2) { bestD2 = d2; best = h; }
      }
      if (best) {
        state.cohort = 'all';
        $('cohort-filter').value = 'all';
        fillSubjects('all', best.subject);
        fillRecords(best.subject, best.id);
        loadRecord(best.id, 0);
        $('explorer').scrollIntoView({ behavior: 'smooth' });
      }
    };
    $(id).onmousemove = event => {
      const g = geometry[id];
      if (!g || !g.hits) return;
      const rect = $(id).getBoundingClientRect();
      const px = event.clientX - rect.left, py = event.clientY - rect.top;
      let best = null, bestD2 = 196;
      for (const h of g.hits) {
        const d2 = (h.px - px) ** 2 + (h.py - py) ** 2;
        if (d2 < bestD2) { bestD2 = d2; best = h; }
      }
      if (best) {
        text('clip-hover-info',
          `悬停录像：${best.id} · ${best.name}（${best.cohort === 'original24' ? '队列 A' : '队列 B'}）| ` +
          `真值均值 ${best.gt.toFixed(2)} BPM vs. 预测均值 ${best.pred.toFixed(2)} BPM（Clip 误差 ${best.absErr.toFixed(3)} BPM）— 点击立即跳转`
        );
      }
    };
  }

  $('subject-chart').onclick = event => {
    const g = geometry['subject-chart'];
    if (!g || !g.rows) return;
    const px = event.clientX - $('subject-chart').getBoundingClientRect().left;
    const idx = Math.floor((px - g.L) / g.step);
    if (idx >= 0 && idx < g.rows.length) {
      const s = g.rows[idx].subject;
      state.cohort = 'all';
      $('cohort-filter').value = 'all';
      fillSubjects('all', s);
      fillRecords(s);
      loadRecord($('record').value, 0);
      $('explorer').scrollIntoView({ behavior: 'smooth' });
    }
  };
  $('subject-chart').onmousemove = event => {
    const g = geometry['subject-chart'];
    if (!g || !g.rows) return;
    const px = event.clientX - $('subject-chart').getBoundingClientRect().left;
    const idx = Math.floor((px - g.L) / g.step);
    if (idx >= 0 && idx < g.rows.length) {
      const it = g.rows[idx];
      text('subject-hover-info',
        `被试 ${it.subject}（${it.cohort === 'original24' ? '队列 A' : '队列 B'}, ${it.n_seconds}s）：` +
        `${g.refLabel} ${it.ref_mae.toFixed(3)} BPM → 本方案 ${it.cur_mae.toFixed(3)} BPM` +
        `（差值 ${(it.cur_mae - it.ref_mae >= 0 ? '+' : '')}${(it.cur_mae - it.ref_mae).toFixed(3)} BPM）— 点击查看该被试录像`
      );
    }
  };

  $('download-csv').onclick = downloadCSV;
  $('download-png').onclick = () => {
    const link = document.createElement('a');
    link.download = `${state.record.id}_${state.proto}_hr.png`;
    link.href = $('hr-chart').toDataURL('image/png');
    link.click();
  };

  let resizeFrame;
  window.addEventListener('resize', () => {
    cancelAnimationFrame(resizeFrame);
    resizeFrame = requestAnimationFrame(() => {
      drawCharts();
      drawCrossSummaryChart();
      renderCrossSubchart();
      drawCrossClipChart();
    });
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });
}

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------
async function init() {
  const isFile = location.protocol === 'file:';
  if (isFile) {
    if ($('portable-download-btn')) $('portable-download-btn').hidden = true;
    if ($('portable-download-link-2')) $('portable-download-link-2').hidden = true;
    if ($('offline-mode-pill')) $('offline-mode-pill').hidden = false;
  }

  const ov = window.__RPPG_OVERVIEW__;
  if (!ov) throw Error('未能载入 data/overview.js，请确认已完整解压包含 data/ 目录的离线包。');
  state.overview = ov;

  text('dataset-description',
    `自采主库 ${ov.n_subjects} 人 / ${ov.n_records} 段（${ov.n_seconds.toLocaleString()}s 多曝光动态路由演示）+ ` +
    `跨数据集 WSST 实测 5 大扩展/公开库（merged48 133段 · PhysDrive 283段 · PixExpo44 118段 · Single-e3 118段 · UBFC 42段）+ VIPL-HR (2,373段) · ` +
    `轻量化统一架构（~140K 参数）`
  );

  $('roi-select').replaceChildren(...ov.roi_names.map((name, i) => option(i, `R${String(i).padStart(2, '0')} ${name}`)));
  COLORS.forEach((color, e) => {
    const span = document.createElement('span'), dot = document.createElement('i');
    dot.style.background = color;
    span.append(dot, document.createTextNode('E' + (e + 1)));
    $('exposure-legend').append(span);
  });

  populateTables(ov);

  bind();
  const params = new URLSearchParams(location.search);
  const reqProto = params.get('proto');
  if (reqProto && PROTO_LABELS[reqProto]) state.proto = reqProto;
  document.querySelectorAll('[data-proto]').forEach(btn => {
    const active = btn.dataset.proto === state.proto;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', String(active));
  });
  renderTopMetrics();

  drawCrossSummaryChart();
  renderCrossTab('physdrive');

  const requested = params.get('record');
  const chosen = ov.records.find(r => r.id === requested || r.name === requested)
    || ov.records.find(r => r.id === 'r035')
    || ov.records[0];
  state.roi = Math.max(0, Math.min(13, parseInt(params.get('roi') || '0', 10) || 0));
  fillSubjects('all', requested ? chosen.subject : 'all');
  fillRecords(requested ? chosen.subject : 'all', chosen.id);
  await loadRecord(chosen.id, Number(params.get('t') ?? (requested ? 0 : 30)));
}

window.rPPGDemo = { state, setPosition, selectROI, setProtocol, loadRecord, contribution, renderCrossTab };
init().catch(showError);
