// Canvas 描画ヘルパ (依存ライブラリなし)
export const COLORS = {
  nn: '#8ecae6', ls: '#3fa7d6', sa: '#ffb703', som: '#90be6d', q: '#f28482', attn: '#c77dff', opt: '#f1f1f1',
  bg: '#0e1120', panel: '#161a2c', grid: '#2a3050', text: '#dfe3f0', dim: '#8a91ad', city: '#f1f1f1',
};

export function prep(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 300, h = canvas.clientHeight || 200;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

/** [0,1]^2 → キャンバス座標 */
export function mapper(w, h, pad = 14) {
  const s = Math.min(w, h) - 2 * pad;
  const ox = (w - s) / 2, oy = (h - s) / 2;
  const f = (p) => [ox + p[0] * s, oy + (1 - p[1]) * s];
  f.inv = (x, y) => [(x - ox) / s, 1 - (y - oy) / s];
  f.s = s;
  return f;
}

export function drawTour(ctx, M, pts, tour, { color = '#fff', width = 2, closed = true, alpha = 1, dash = null } = {}) {
  if (!tour || tour.length < 2) return;
  ctx.save();
  ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = 'round';
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath();
  tour.forEach((c, i) => { const [x, y] = M(pts[c]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  if (closed) ctx.closePath();
  ctx.stroke();
  ctx.restore();
}

export function drawCities(ctx, M, pts, { r = 3.2, color = COLORS.city, labels = false, highlight = null, sizes = null, fills = null } = {}) {
  ctx.save();
  pts.forEach((p, i) => {
    const [x, y] = M(p);
    ctx.beginPath();
    ctx.arc(x, y, sizes ? sizes[i] : r, 0, 2 * Math.PI);
    ctx.fillStyle = fills ? fills[i] : color;
    ctx.fill();
    if (highlight && highlight.has(i)) { ctx.strokeStyle = '#ffd60a'; ctx.lineWidth = 2; ctx.stroke(); }
    if (labels) { ctx.fillStyle = COLORS.dim; ctx.font = '10px ui-monospace, monospace'; ctx.fillText(i, x + 4, y - 4); }
  });
  ctx.restore();
}

export function edge(ctx, M, a, b, color, width = 2, alpha = 1, dash = null) {
  ctx.save(); ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = width;
  if (dash) ctx.setLineDash(dash);
  const [x1, y1] = M(a), [x2, y2] = M(b);
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke(); ctx.restore();
}

export function arrow(ctx, M, a, b, color, width = 2, alpha = 1) {
  const [x1, y1] = M(a), [x2, y2] = M(b);
  const ang = Math.atan2(y2 - y1, x2 - x1), L = Math.hypot(x2 - x1, y2 - y1);
  if (L < 1) return;
  const hx = x2 - 6 * Math.cos(ang), hy = y2 - 6 * Math.sin(ang);
  ctx.save(); ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width;
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(hx, hy); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(x2, y2);
  ctx.lineTo(hx - 4 * Math.sin(ang), hy + 4 * Math.cos(ang)); ctx.lineTo(hx + 4 * Math.sin(ang), hy - 4 * Math.cos(ang));
  ctx.closePath(); ctx.fill(); ctx.restore();
}

export function label(ctx, text, x, y, { color = COLORS.text, size = 12, align = 'left', bold = false, base = 'alphabetic' } = {}) {
  ctx.save(); ctx.fillStyle = color; ctx.font = `${bold ? '600 ' : ''}${size}px system-ui, sans-serif`;
  ctx.textAlign = align; ctx.textBaseline = base; ctx.fillText(text, x, y); ctx.restore();
}

/* ---------- カラーマップ ---------- */
const VIRIDIS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
export function viridis(t) {
  t = Math.min(1, Math.max(0, t)); const k = t * (VIRIDIS.length - 1), i = Math.min(VIRIDIS.length - 2, Math.floor(k)), f = k - i;
  const a = VIRIDIS[i], b = VIRIDIS[i + 1];
  return `rgb(${a[0] + f * (b[0] - a[0]) | 0},${a[1] + f * (b[1] - a[1]) | 0},${a[2] + f * (b[2] - a[2]) | 0})`;
}
export function diverging(t) { // t ∈ [-1,1]: 青 - 暗 - 赤
  t = Math.max(-1, Math.min(1, t));
  if (t < 0) { const f = -t; return `rgb(${30 + f * 10 | 0},${40 + f * 110 | 0},${60 + f * 190 | 0})`; }
  return `rgb(${60 + t * 195 | 0},${40 + t * 40 | 0},${50 + t * 10 | 0})`;
}
export const hue = (t, s = 75, l = 60) => `hsl(${(360 * t) % 360},${s}%,${l}%)`;

/** ヒートマップ。data: 長さ r*c, opts.mode: 'seq' | 'div' */
export function heatmap(canvas, data, r, c, { mode = 'seq', title = '', mask = null, xlabel = '', ylabel = '', vmin = null, vmax = null, marks = null, rowLabels = null } = {}) {
  const { ctx, w, h } = prep(canvas);
  const top = title ? 20 : 4, left = ylabel ? 26 : 6, bottom = xlabel ? 18 : 6, right = 46;
  const cw = (w - left - right) / c, ch = (h - top - bottom) / r;
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < r * c; i++) { if (mask && mask(i)) continue; const v = data[i]; if (!isFinite(v)) continue; lo = Math.min(lo, v); hi = Math.max(hi, v); }
  if (vmin !== null) lo = vmin; if (vmax !== null) hi = vmax;
  if (!isFinite(lo)) { lo = 0; hi = 1; }
  const am = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
  for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) {
    const k = i * c + j;
    if (mask && mask(k)) ctx.fillStyle = '#05060c';
    else ctx.fillStyle = mode === 'div' ? diverging(data[k] / am) : viridis(hi > lo ? (data[k] - lo) / (hi - lo) : 0.5);
    ctx.fillRect(left + j * cw, top + i * ch, Math.ceil(cw), Math.ceil(ch));
  }
  if (marks) { ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5; for (const [i, j] of marks) ctx.strokeRect(left + j * cw + 0.5, top + i * ch + 0.5, cw - 1, ch - 1); }
  if (title) label(ctx, title, left, 14, { size: 12, color: COLORS.text });
  if (xlabel) label(ctx, xlabel, left + (w - left - right) / 2, h - 4, { size: 10, color: COLORS.dim, align: 'center' });
  if (ylabel) { ctx.save(); ctx.translate(10, top + (h - top - bottom) / 2); ctx.rotate(-Math.PI / 2); label(ctx, ylabel, 0, 0, { size: 10, color: COLORS.dim, align: 'center' }); ctx.restore(); }
  if (rowLabels && ch >= 9) rowLabels.forEach((t, i) => label(ctx, t, left - 2, top + i * ch + ch / 2, { size: 9, color: COLORS.dim, align: 'right', base: 'middle' }));
  // カラーバー
  const bx = w - right + 8, bh = h - top - bottom;
  for (let y = 0; y < bh; y++) { const t = 1 - y / bh; ctx.fillStyle = mode === 'div' ? diverging(2 * t - 1) : viridis(t); ctx.fillRect(bx, top + y, 8, 1); }
  const fmt = (v) => (Math.abs(v) >= 100 || (Math.abs(v) < 0.01 && v !== 0) ? v.toExponential(1) : v.toFixed(2));
  label(ctx, fmt(mode === 'div' ? am : hi), bx + 10, top + 8, { size: 9, color: COLORS.dim });
  label(ctx, fmt(mode === 'div' ? -am : lo), bx + 10, top + bh, { size: 9, color: COLORS.dim });
  return { left, top, cw, ch };
}

/** 折れ線グラフ。series: [{name, data, color, xs?, dash?}] */
export function lineChart(canvas, series, { title = '', logY = false, ymin = null, ymax = null, xlabel = '', hline = null, marker = null, smooth = 0 } = {}) {
  const { ctx, w, h } = prep(canvas);
  const S = series.filter((s) => s.data && s.data.length);
  const hasLegend = S.some((s) => s.name);
  const L = 44, R = 8, T = (title ? 22 : 8) + (hasLegend ? 14 : 0), B = xlabel ? 28 : 18;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  const tr = (v) => (logY ? Math.log10(Math.max(v, 1e-12)) : v);
  const sm = (arr) => { if (!smooth || arr.length < 3) return arr; const o = []; let e = arr[0]; for (const v of arr) { e = smooth * e + (1 - smooth) * v; o.push(e); } return o; };
  const pre = S.map((s) => ({ ...s, ys: sm(s.data), xs: s.xs || s.data.map((_, i) => i) }));
  for (const s of pre) { s.xs.forEach((x) => { x0 = Math.min(x0, x); x1 = Math.max(x1, x); }); s.ys.forEach((y) => { if (isFinite(y)) { y0 = Math.min(y0, tr(y)); y1 = Math.max(y1, tr(y)); } }); }
  if (hline !== null) { y0 = Math.min(y0, tr(hline)); y1 = Math.max(y1, tr(hline)); }
  if (ymin !== null) y0 = tr(ymin); if (ymax !== null) y1 = tr(ymax);
  if (!isFinite(x0)) { x0 = 0; x1 = 1; y0 = 0; y1 = 1; }
  if (x1 === x0) x1 = x0 + 1;
  if (y1 === y0) { y1 += 0.5; y0 -= 0.5; }
  const pad = (y1 - y0) * 0.06; y0 -= pad; y1 += pad;
  const X = (x) => L + ((x - x0) / (x1 - x0)) * (w - L - R);
  const Y = (y) => T + (1 - (tr(y) - y0) / (y1 - y0)) * (h - T - B);
  ctx.strokeStyle = COLORS.grid; ctx.lineWidth = 1; ctx.font = '10px system-ui'; ctx.fillStyle = COLORS.dim;
  for (let k = 0; k <= 4; k++) {
    const yy = y0 + (k / 4) * (y1 - y0), py = T + (1 - k / 4) * (h - T - B);
    ctx.beginPath(); ctx.moveTo(L, py); ctx.lineTo(w - R, py); ctx.stroke();
    const v = logY ? Math.pow(10, yy) : yy;
    ctx.textAlign = 'right'; ctx.fillText(Math.abs(v) >= 1000 || (Math.abs(v) < 0.01 && v !== 0) ? v.toExponential(1) : v.toFixed(Math.abs(v) < 1 ? 3 : 2), L - 4, py + 3);
  }
  ctx.textAlign = 'center';
  ctx.fillText(Math.round(x0), L, h - B + 12); ctx.fillText(Math.round(x1), w - R - 8, h - B + 12);
  if (xlabel) ctx.fillText(xlabel, L + (w - L - R) / 2, h - 6);
  if (hline !== null) { ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = '#ffffff88'; ctx.beginPath(); ctx.moveTo(L, Y(hline)); ctx.lineTo(w - R, Y(hline)); ctx.stroke(); ctx.restore(); }
  for (const s of pre) {
    ctx.save(); ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 1.6; if (s.dash) ctx.setLineDash(s.dash);
    ctx.globalAlpha = s.alpha ?? 1;
    ctx.beginPath();
    const step = Math.max(1, Math.floor(s.ys.length / 1500));
    let started = false;
    for (let i = 0; i < s.ys.length; i += step) { if (!isFinite(s.ys[i])) continue; const px = X(s.xs[i]), py = Y(s.ys[i]); started ? ctx.lineTo(px, py) : ctx.moveTo(px, py); started = true; }
    ctx.stroke(); ctx.restore();
  }
  if (marker !== null) { ctx.save(); ctx.strokeStyle = '#ffd60a'; ctx.beginPath(); ctx.moveTo(X(marker), T); ctx.lineTo(X(marker), h - B); ctx.stroke(); ctx.restore(); }
  if (title) label(ctx, title, L, 15, { size: 12 });
  // 凡例
  let lx = w - R;
  ctx.font = '10px system-ui';
  for (const s of [...pre].reverse()) {
    if (!s.name) continue;
    const last = s.data[s.data.length - 1];
    const txt = `${s.name}${typeof last === 'number' ? ' ' + (Math.abs(last) < 0.01 && last !== 0 ? last.toExponential(1) : last.toFixed(3)) : ''}`;
    const tw = ctx.measureText(txt).width;
    lx -= tw + 16;
    const ly = title ? 30 : 14;
    ctx.fillStyle = s.color; ctx.fillRect(lx, ly - 5, 10, 3);
    ctx.fillStyle = COLORS.text; ctx.textAlign = 'left'; ctx.fillText(txt, lx + 13, ly);
  }
}

/** 横棒/縦棒グラフ */
export function barChart(canvas, values, { title = '', colors = null, labels = null, logY = false, highlight = -1, ymax = null, fmt = null } = {}) {
  const { ctx, w, h } = prep(canvas);
  const n = values.length;
  const rot = labels && (w - 42) / n < 40;
  const L = 36, R = 6, T = title ? 22 : 6, B = labels ? (rot ? 52 : 22) : 12;
  const lmin = logY ? Math.floor(Math.min(...values.filter((v) => v > 0).map(Math.log10), 0)) - 0.3 : 0;
  const tr = (v) => (logY ? Math.max(0, Math.log10(Math.max(v, 1e-12)) - lmin) : v);
  let hi = ymax ?? 1.15 * Math.max(...values.map(tr), 1e-9);
  const bw = (w - L - R) / n;
  ctx.strokeStyle = COLORS.grid; ctx.beginPath(); ctx.moveTo(L, h - B); ctx.lineTo(w - R, h - B); ctx.stroke();
  values.forEach((v, i) => {
    const bh = Math.max(0, (tr(v) / hi) * (h - T - B));
    ctx.fillStyle = colors ? (typeof colors === 'function' ? colors(i, v) : colors[i]) : '#7aa2f7';
    ctx.fillRect(L + i * bw + bw * 0.12, h - B - bh, bw * 0.76, bh);
    if (i === highlight) { ctx.strokeStyle = '#ffd60a'; ctx.lineWidth = 2; ctx.strokeRect(L + i * bw + bw * 0.12, h - B - bh, bw * 0.76, bh); }
    if (labels) {
      ctx.save(); ctx.translate(L + i * bw + bw / 2, h - B + 4); ctx.rotate(rot ? Math.PI / 4 : 0);
      ctx.fillStyle = COLORS.dim; ctx.font = '10px system-ui'; ctx.textAlign = rot ? 'left' : 'center'; ctx.textBaseline = 'top';
      ctx.fillText(labels[i], 0, 0); ctx.restore();
    }
    if (fmt && bw > 28) label(ctx, fmt(v), L + i * bw + bw / 2, h - B - bh - 3, { size: 10, align: 'center', color: COLORS.text });
  });
  if (title) label(ctx, title, L, 15, { size: 12 });
  label(ctx, logY ? '10^' + (hi / 1.15 + lmin).toFixed(1) : (hi >= 10 ? hi.toFixed(0) : hi.toFixed(2)), L - 4, T + 8, { size: 9, align: 'right', color: COLORS.dim });
}

/** 散布図 */
export function scatter(canvas, xs, ys, { colors = null, title = '', labels = null, sizes = null, links = null } = {}) {
  const { ctx, w, h } = prep(canvas);
  const T = title ? 22 : 6, P = 12;
  const lo = (a) => Math.min(...a), hi = (a) => Math.max(...a);
  const x0 = lo(xs), x1 = hi(xs), y0 = lo(ys), y1 = hi(ys);
  const X = (x) => P + ((x - x0) / (x1 - x0 || 1)) * (w - 2 * P);
  const Y = (y) => T + (1 - (y - y0) / (y1 - y0 || 1)) * (h - T - P);
  if (links) { ctx.strokeStyle = '#ffffff30'; ctx.lineWidth = 1; ctx.beginPath(); links.forEach((k, i) => { i ? ctx.lineTo(X(xs[k]), Y(ys[k])) : ctx.moveTo(X(xs[k]), Y(ys[k])); }); ctx.closePath(); ctx.stroke(); }
  xs.forEach((x, i) => {
    ctx.beginPath(); ctx.arc(X(x), Y(ys[i]), sizes ? sizes[i] : 4, 0, 2 * Math.PI);
    ctx.fillStyle = colors ? colors[i] : '#7aa2f7'; ctx.fill();
    if (labels) label(ctx, labels[i], X(x) + 5, Y(ys[i]) - 4, { size: 9, color: COLORS.dim });
  });
  if (title) label(ctx, title, P, 15, { size: 12 });
}
