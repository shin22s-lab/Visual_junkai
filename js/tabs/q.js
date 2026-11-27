import { S, onInstance, visible } from '../state.js?v=9719cdd940';
import { QLearner } from '../ml/qlearn.js?v=9719cdd940';
import * as A from '../algos.js?v=9719cdd940';
import { tourLength } from '../core.js?v=9719cdd940';
import { prep, mapper, drawTour, drawCities, arrow, heatmap, lineChart, barChart, viridis, COLORS } from '../draw.js?v=9719cdd940';

const $ = (id) => document.getElementById(id);
let ql = null, playing = false, raf = 0, refLen = null, sel = 0;

function reset() {
  ql = new QLearner(S.pts, { alpha: +$('q-alpha').value, gamma: +$('q-gamma').value, init: $('q-init').value });
  refLen = tourLength(A.localSearch(S.D, S.n, A.nearestNeighbor(S.D, S.n, 0)), S.D, S.n);
  ql.recordGreedy();
  sel = 0;
  playing = false; $('q-play').textContent = '▶ 学習';
}

function draw() {
  if (!ql) return;
  const { pts, n } = S, Q = ql.Q;
  const { ctx, w, h } = prep($('q-map'));
  const M = mapper(w, h);
  const g = ql.greedyTour();
  drawTour(ctx, M, pts, g, { color: '#ffffff', width: 1.6, alpha: 0.55 });
  if (ql.lastPath) drawTour(ctx, M, pts, ql.lastPath, { color: COLORS.q, width: 1.2, alpha: 0.6, closed: true });
  // 各都市の argmax 行動 (訪問済みを無視した「素の」好み)
  for (let s = 0; s < n; s++) {
    let b1 = -1, v1 = -Infinity, v2 = -Infinity;
    for (let a = 0; a < n; a++) { if (a === s || a === ql.start) continue; const v = Q[s * n + a]; if (v > v1) { v2 = v1; v1 = v; b1 = a; } else if (v > v2) v2 = v; }
    if (b1 < 0) continue;
    const conf = Math.min(1, (v1 - v2) / 0.1);
    arrow(ctx, M, pts[s], pts[b1], COLORS.attn, 1 + 3 * conf, 0.35 + 0.6 * conf);
  }
  drawCities(ctx, M, pts, { r: 3.4, labels: n <= 30, highlight: new Set([sel]) });
  const gl = tourLength(g, S.D, n);
  $('q-status').textContent = `episode ${ql.ep}/${ql.E}  ε=${ql.eps.toFixed(3)}  貪欲方策=${gl.toFixed(4)}  学習中最良=${ql.bestLen === Infinity ? '-' : ql.bestLen.toFixed(4)}  (2-opt解比 ${(100 * (Math.min(gl, ql.bestLen) / refLen - 1)).toFixed(1)}%)`;
  charts(g);
}

function charts(g) {
  const n = S.n, Q = ql.Q;
  const marks = g.map((s, i) => [s, g[(i + 1) % n]]).filter(([, a]) => a !== ql.start);
  const msk = (k) => Math.floor(k / n) === k % n || k % n === ql.start; // 対角と出発都市の列は行動として選ばれない
  heatmap($('q-heat'), Q, n, n, { title: 'Q(s, a)  行=今いる都市 / 列=次の都市 (□=貪欲方策)', mask: msk, marks, xlabel: 'a', ylabel: 's' });
  const NV = Float64Array.from(ql.N, (v) => Math.log10(1 + v));
  heatmap($('q-visits'), NV, n, n, { title: '訪問回数 log₁₀(1+N(s,a))', mask: msk, xlabel: 'a', ylabel: 's' });
  const row = [], cols = [];
  let dmax = 0; for (let a = 0; a < n; a++) dmax = Math.max(dmax, S.D[sel * n + a]);
  for (let a = 0; a < n; a++) { const no = a === sel || a === ql.start; row.push(no ? 0 : -Q[sel * n + a]); cols.push(no ? '#333' : viridis(1 - S.D[sel * n + a] / dmax)); }
  let best = -1, bv = Infinity; for (let a = 0; a < n; a++) if (a !== sel && a !== ql.start && row[a] < bv) { bv = row[a]; best = a; }
  barChart($('q-row'), row, { title: `都市 ${sel} の行: −Q(${sel}, a) = 推定残りコスト (色: 明るい = 近い都市) / 黄枠 = argmax`, colors: cols, highlight: best, labels: n <= 40 ? row.map((_, i) => String(i)) : null });
  const H = ql.history;
  const gx = H.greedyLen.map((_, i) => Math.round((i * ql.ep) / Math.max(1, H.greedyLen.length - 1)));
  lineChart($('q-len'), [
    { name: 'エピソード長', data: H.epLen, color: COLORS.q, alpha: 0.35, width: 1 },
    { name: '最良', data: H.bestLen, color: '#ffd60a' },
    { name: '貪欲方策', data: H.greedyLen, xs: gx, color: '#ffffff' },
  ], { title: '巡回長 (破線 = 2-opt+Or-opt)', hline: refLen });
  lineChart($('q-td'), [{ name: '|TD誤差| 平均', data: H.td, color: '#7aa2f7' }, { name: 'ε', data: H.eps, color: '#ffb703' }], { title: 'TD 誤差と探索率', smooth: 0.9 });
}

function loop() {
  cancelAnimationFrame(raf);
  if (!playing || !visible('q')) return;
  const sp = +$('q-speed').value, recEvery = Math.max(1, Math.floor(ql.E / 300));
  for (let i = 0; i < sp && !ql.done(); i++) { ql.episode(); if (ql.ep % recEvery === 0) ql.recordGreedy(); }
  draw();
  if (ql.done()) { playing = false; $('q-play').textContent = '▶ 学習'; return; }
  raf = requestAnimationFrame(loop);
}

export function init() {
  $('q-play').onclick = () => { if (ql.done()) reset(); playing = !playing; $('q-play').textContent = playing ? '❚❚ 停止' : '▶ 学習'; loop(); };
  $('q-step').onclick = () => { playing = false; ql.episode(); ql.recordGreedy(); draw(); };
  $('q-reset').onclick = () => { reset(); draw(); };
  for (const id of ['q-alpha', 'q-gamma', 'q-init']) $(id).onchange = () => { reset(); draw(); };
  $('q-map').addEventListener('click', (e) => {
    const r = $('q-map').getBoundingClientRect(), M = mapper(r.width, r.height);
    const [x, y] = M.inv(e.clientX - r.left, e.clientY - r.top);
    let b = 0, bd = Infinity; S.pts.forEach((p, i) => { const d = Math.hypot(p[0] - x, p[1] - y); if (d < bd) { bd = d; b = i; } });
    sel = b; draw();
  });
  onInstance(() => { reset(); if (visible('q')) draw(); });
}
export function onShow() { draw(); if (playing) loop(); }
