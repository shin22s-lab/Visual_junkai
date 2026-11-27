import { S, onInstance, visible } from '../state.js?v=ae5ea75e1e';
import { SOM } from '../ml/som.js?v=ae5ea75e1e';
import * as A from '../algos.js?v=ae5ea75e1e';
import { tourLength } from '../core.js?v=ae5ea75e1e';
import { prep, mapper, drawTour, drawCities, lineChart, barChart, hue, COLORS } from '../draw.js?v=ae5ea75e1e';

const $ = (id) => document.getElementById(id);
let som = null, playing = false, raf = 0, refLen = null;

function reset() {
  som = new SOM(S.pts, { ratio: +$('s-ratio').value || 3 });
  som.record();
  const nn = A.nearestNeighbor(S.D, S.n, 0);
  refLen = tourLength(A.localSearch(S.D, S.n, nn), S.D, S.n);
  playing = false; $('s-play').textContent = '▶ 学習';
}

function draw() {
  if (!som) return;
  const { ctx, w, h } = prep($('s-map'));
  const M = mapper(w, h);
  const W = som.W, K = som.M, last = som.last;
  // リング (ニューロン間を結ぶ)
  ctx.save(); ctx.strokeStyle = '#ffffff40'; ctx.lineWidth = 1; ctx.beginPath();
  for (let k = 0; k <= K; k++) { const [x, y] = M([W[2 * (k % K)], W[2 * (k % K) + 1]]); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
  ctx.stroke(); ctx.restore();
  drawTour(ctx, M, S.pts, som.tour(), { color: '#ffffff', width: 1.4, alpha: 0.35 });
  // 提示中の都市 → 勝者
  if (last) {
    const [cx, cy] = M(S.pts[last.city]);
    ctx.save(); ctx.strokeStyle = '#ffd60a'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(cx, cy, 9, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
  }
  for (let k = 0; k < K; k++) {
    const [x, y] = M([W[2 * k], W[2 * k + 1]]);
    const hk = last ? last.h[k] : 0;
    ctx.beginPath(); ctx.arc(x, y, 1.8 + 6 * hk, 0, 2 * Math.PI);
    ctx.fillStyle = hue(k / K, 70, 55 + 15 * hk); ctx.globalAlpha = 0.55 + 0.45 * hk; ctx.fill(); ctx.globalAlpha = 1;
    if (last && k === last.winner) { ctx.strokeStyle = '#ffd60a'; ctx.lineWidth = 2; ctx.stroke(); }
  }
  drawCities(ctx, M, S.pts, { r: 2.6 });
  const L = som.history.tourLen.at(-1);
  $('s-status').textContent = `iter ${som.it}/${som.T}  η=${som.lr.toFixed(3)}  σ=${som.sigma.toFixed(2)}  neurons=${K}  巡回長=${L.toFixed(4)}  (2-opt解比 ${(100 * (L / refLen - 1)).toFixed(1)}%)`;
  charts();
}

function charts() {
  const K = som.M, last = som.last;
  // 近傍関数 (勝者を中心に回転)
  const half = Math.floor(K / 2), xs = [], hs = [];
  const s = som.sigma;
  for (let r = -half; r <= half; r++) { xs.push(r); hs.push(Math.exp(-(r * r) / (2 * s * s))); }
  lineChart($('s-h'), [{ name: 'h(r)', data: hs, xs, color: COLORS.som, width: 2 }], { title: `近傍関数 h(r) — リング上の距離 r (σ=${s.toFixed(2)})`, ymin: 0, ymax: 1 });
  const H = som.history;
  lineChart($('s-sched'), [
    { name: 'η (学習率)', data: H.lr, xs: H.it, color: '#ffb703' },
    { name: 'σ/σ₀', data: H.sigma.map((x) => x / som.s0), xs: H.it, color: COLORS.som },
  ], { title: 'スケジュール (対数軸)', logY: true });
  lineChart($('s-loss'), [
    { name: '巡回長', data: H.tourLen, xs: H.it, color: '#ffffff' },
    { name: 'リング長', data: H.ringLen, xs: H.it, color: COLORS.som, alpha: 0.8 },
    { name: '量子化誤差×10', data: H.qerr.map((x) => 10 * x), xs: H.it, color: '#f28482' },
  ], { title: '学習曲線 (破線 = 2-opt+Or-opt の解)', hline: refLen });
  const wc = Array.from(som.winCount);
  barChart($('s-win'), wc, { title: `ニューロンごとの勝利回数 (0 = 死にニューロン: ${wc.filter((x) => x === 0).length}/${K})`, colors: wc.map((_, k) => hue(k / K, 70, 55)), highlight: last ? last.winner : -1 });
}

function loop() {
  cancelAnimationFrame(raf);
  if (!playing || !visible('som')) return;
  const sp = +$('s-speed').value;
  const recEvery = Math.max(1, Math.floor(som.T / 300));
  for (let i = 0; i < sp && !som.done(); i++) { som.step(); if (som.it % recEvery === 0) som.record(); }
  draw();
  if (som.done()) { som.record(); playing = false; $('s-play').textContent = '▶ 学習'; draw(); return; }
  raf = requestAnimationFrame(loop);
}

export function init() {
  $('s-play').onclick = () => { if (som.done()) reset(); playing = !playing; $('s-play').textContent = playing ? '❚❚ 停止' : '▶ 学習'; loop(); };
  $('s-step').onclick = () => { playing = false; som.step(); som.record(); draw(); };
  $('s-reset').onclick = () => { reset(); draw(); };
  $('s-ratio').onchange = () => { reset(); draw(); };
  onInstance(() => { reset(); if (visible('som')) draw(); });
}
export function onShow() { draw(); if (playing) loop(); }
