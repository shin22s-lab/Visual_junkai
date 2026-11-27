import { S, onInstance, visible, pca2 } from '../state.js?v=e869abac31';
import { AttentionModel, Trainer } from '../ml/attention.js?v=e869abac31';
import { randomInstance, distMatrix, tourLength } from '../core.js?v=e869abac31';
import * as A from '../algos.js?v=e869abac31';
import { prep, mapper, drawTour, drawCities, edge, heatmap, lineChart, barChart, scatter, viridis, hue, COLORS } from '../draw.js?v=e869abac31';

const $ = (id) => document.getElementById(id);
let trainer = null, training = false, raf = 0, ins = null, sel = -1, val = null;
// 表示用の履歴 (事前学習分 + ブラウザでの追加学習分)
let H = null;

function freshHistory(fromPre) {
  H = { x: [], meanLen: [], bestLen: [], entropy: [], gapX: [], gap: [], gnorm: [], offset: 0, preSteps: 0 };
  if (fromPre && S.pretrained.history) {
    for (const r of S.pretrained.history) { H.gapX.push(r.step); H.gap.push(100 * r.gap); H.x.push(r.step); H.meanLen.push(r.meanLen); H.entropy.push(r.entropy); H.bestLen.push(NaN); }
    H.offset = S.pretrained.steps; H.preSteps = S.pretrained.steps;
  }
}

function makeTrainer() {
  trainer = new Trainer(S.model, { n: +$('m-n').value || 20, batch: 8, samples: 8, lr: +$('m-lr').value || 1e-3, seed: (Math.random() * 1e9) | 0 });
  const n = trainer.n;
  val = Array.from({ length: 6 }, (_, s) => randomInstance(n, 9000 + s)).map((P) => { const D = distMatrix(P); return { P, D, ref: tourLength(A.localSearch(D, n, A.bestNearestNeighbor(D, n)), D, n) }; });
}
function evalGap() { const n = trainer.n; return 100 * val.reduce((s, v) => s + tourLength(S.model.solve(v.P), v.D, n) / v.ref - 1, 0) / val.length; }

function setStatus(extra = '') {
  $('m-status').textContent = `${S.modelTag} · パラメータ ${S.model.nParams().toLocaleString()} 個${trainer ? ` · 追加学習 ${trainer.step} step` : ''} ${extra}`;
}

function populateSelectors() {
  $('m-layer').innerHTML = S.model.L.map((_, i) => `<option value="${i}">${i + 1}</option>`).join('');
  $('m-param').innerHTML = S.model.params().map((p, i) => `<option value="${i}">${p.name} [${p.r}×${p.c}]</option>`).join('');
  $('m-param').value = String(S.model.params().findIndex((p) => p.name === 'Dec.W_ctx'));
}

function inspect() {
  ins = S.model.inspect(S.pts);
  const t = $('m-t'); t.max = S.n - 1; if (+t.value > S.n - 1) t.value = 0;
}

/* ---------- 描画 ---------- */
function drawTraining() {
  lineChart($('m-len'), [
    { name: 'サンプル平均長', data: H.meanLen, xs: H.x, color: COLORS.attn },
    { name: 'K本中の最良', data: H.bestLen, xs: H.x, color: '#7aa2f7' },
  ], { title: `学習中の巡回長 (n=${trainer ? trainer.n : S.pretrained.n})`, smooth: 0.8, marker: H.preSteps || null });
  lineChart($('m-gap'), [{ name: 'greedy', data: H.gap, xs: H.gapX, color: '#ffd60a' }], { title: '検証 gap [%] (対 2-opt+Or-opt)', marker: H.preSteps || null });
  lineChart($('m-ent'), [{ name: 'nat/step', data: H.entropy, xs: H.x, color: '#57e389' }], { title: '方策エントロピー', smooth: 0.8, marker: H.preSteps || null });
  const g = trainer?.lastGrad;
  if (g) barChart($('m-gn'), g.stats.map((s) => s.gnorm), { title: `勾配ノルム (層ごと, 対数) 全体 ${g.total.toExponential(1)}`, logY: true, labels: g.stats.map((s) => s.name.replace('Dec.', 'D.').replace('FF_', '')), colors: g.stats.map((s) => (s.name.startsWith('Dec') ? COLORS.attn : s.name.startsWith('L1') ? '#7aa2f7' : s.name.startsWith('L0') ? '#3fa7d6' : '#90be6d')) });
  else { const { ctx, w, h } = prep($('m-gn')); ctx.fillStyle = COLORS.dim; ctx.font = '12px system-ui'; ctx.fillText('学習を開始すると層ごとの勾配ノルムを表示', 12, h / 2); }
}

function drawBatch() {
  const box = $('m-batch');
  const b = trainer?.lastBatch;
  if (!b) { box.innerHTML = '<div class="small" style="grid-column:1/-1;padding:8px">▶ 学習 を押すとここにサンプル巡回と advantage が出ます</div>'; return; }
  if (box.children.length !== b.tours.length) box.innerHTML = b.tours.map((_, k) => `<div><canvas id="m-b${k}"></canvas><div class="cap" id="m-bc${k}"></div></div>`).join('');
  const am = Math.max(...b.adv.map(Math.abs)) || 1;
  b.tours.forEach((t, k) => {
    const { ctx, w, h } = prep($('m-b' + k)), M = mapper(w, h, 6);
    const a = b.adv[k] / am;
    const col = a < 0 ? `rgb(${90 - 40 * a},${150 - 60 * a},255)` : `rgb(255,${130 - 70 * a},${110 - 70 * a})`;
    drawTour(ctx, M, b.pts, t, { color: col, width: 1.6 });
    drawCities(ctx, M, b.pts, { r: 1.8 });
    $('m-bc' + k).textContent = `L=${b.lens[k].toFixed(2)}  A=${b.adv[k] >= 0 ? '+' : ''}${b.adv[k].toFixed(2)}`;
  });
}

function drawInspect() {
  if (!ins) return;
  const { pts, n } = S, t = +$('m-t').value, st = ins.steps[t];
  const tour = ins.tour;
  const pos = new Array(n); tour.forEach((c, i) => (pos[c] = i));
  // --- 地図
  const { ctx, w, h } = prep($('m-map')), M = mapper(w, h);
  drawTour(ctx, M, pts, tour, { color: '#ffffff', width: 1, alpha: 0.12 });
  drawTour(ctx, M, pts, tour.slice(0, t + 1), { color: '#ffffff', width: 2.2, closed: false });
  const l = +$('m-layer').value || 0;
  if (sel >= 0) {
    const att = ins.attn[l];
    let mx = 0; for (let j = 0; j < n; j++) mx = Math.max(mx, att[sel * n + j]);
    for (let j = 0; j < n; j++) edge(ctx, M, pts[sel], pts[j], '#4cc9f0', 0.5 + 4 * att[sel * n + j] / mx, 0.15 + 0.85 * att[sel * n + j] / mx);
  }
  const pmax = Math.max(...st.p);
  const sizes = [], fills = [];
  for (let j = 0; j < n; j++) { const p = st.p[j]; sizes.push(p > 0 ? 3 + 15 * Math.sqrt(p / pmax) : 2.2); fills.push(p > 0 ? viridis(0.15 + 0.85 * p / pmax) : '#555b78'); }
  drawCities(ctx, M, pts, { sizes, fills, highlight: new Set([st.chosen, ...(sel >= 0 ? [sel] : [])]), labels: n <= 30 });
  const L = tourLength(tour, S.D, n);
  $('m-tval').textContent = `t=${t}: 選択 都市${st.chosen} (π=${st.p[st.chosen].toFixed(3)}, 最大候補 π=${pmax.toFixed(3)})  greedy 巡回長=${L.toFixed(4)}`;
  // --- ポインタ確率 (列を訪問順に並べ替え)
  const P = new Float32Array(n * n);
  ins.steps.forEach((s, i) => { for (let j = 0; j < n; j++) P[i * n + pos[j]] = s.p[j]; });
  heatmap($('m-ptr'), P, n, n, { title: 'ポインタ確率 π (行=step, 列=訪問順)', marks: [[t, t]], xlabel: '都市 (訪問順)', ylabel: 'step', vmin: 0, vmax: 1 });
  // --- 自己注意 (行列とも訪問順)
  const att = ins.attn[l], AT = new Float32Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) AT[pos[i] * n + pos[j]] = att[i * n + j];
  heatmap($('m-att'), AT, n, n, { title: `エンコーダ自己注意 層${l + 1} (行列とも訪問順)`, xlabel: 'key 都市', ylabel: 'query 都市', marks: sel >= 0 ? [[pos[sel], pos[sel]]] : null });
  // --- 埋め込み PCA
  const Hf = ins.H[ins.H.length - 1], pc = pca2(Hf, n, ins.d);
  scatter($('m-pca'), pc.x, pc.y, { title: `最終層埋め込みの PCA (寄与率 ${(100 * pc.explained[0]).toFixed(0)}%+${(100 * pc.explained[1]).toFixed(0)}%) 色=訪問順`, colors: tour.map((_, i) => hue(pos[i] / n * 0.85)), labels: n <= 25 ? tour.map((_, i) => String(i)) : null, links: tour });
  // --- 重み
  const p = S.model.params()[+$('m-param').value];
  if (p) heatmap($('m-w'), p.d, p.r, p.c, { mode: 'div', title: `重み ${p.name} [${p.r}×${p.c}]` });
  // --- ステップ t の確率分布
  const order = tour.map((c) => st.p[c]);
  barChart($('m-prob'), order, { title: `ステップ t=${t} の π (都市を訪問順に整列, 灰=訪問済み)`, colors: (i, v) => (v > 0 ? viridis(0.15 + 0.85 * v / pmax) : '#30354f'), highlight: t });
}

function drawAll() { drawTraining(); drawBatch(); drawInspect(); setStatus(); }

/* ---------- 学習ループ ---------- */
function loop() {
  cancelAnimationFrame(raf);
  if (!training) return;
  const t0 = performance.now();
  let did = 0;
  do {
    const r = trainer.trainStep(); did++;
    const s = H.offset + trainer.step;
    const hh = trainer.history;
    H.x.push(s); H.meanLen.push(r.meanLen); H.bestLen.push(hh.bestLen.at(-1)); H.entropy.push(hh.entropy.at(-1));
    if (trainer.step % 25 === 0) { H.gapX.push(s); H.gap.push(evalGap()); }
  } while (performance.now() - t0 < 30 && did < 4);
  if (visible('attn')) {
    if (trainer.step % 3 === 0) { if (S.n <= 60) inspect(); drawAll(); } else { drawTraining(); setStatus(); }
  }
  raf = requestAnimationFrame(loop);
}

export function init() {
  freshHistory(true);
  $('m-train').onclick = () => {
    if (!trainer) makeTrainer();
    training = !training;
    $('m-train').textContent = training ? '❚❚ 停止' : '▶ 学習';
    if (training) { S.modelTag = S.modelTag.includes('追加学習') || S.modelTag.includes('ランダム') ? S.modelTag : S.modelTag + ' + 追加学習'; loop(); }
  };
  $('m-pre').onclick = () => {
    training = false; $('m-train').textContent = '▶ 学習';
    S.model = new AttentionModel(S.pretrained.cfg); S.model.load(S.pretrained);
    S.modelTag = `事前学習済み (n=${S.pretrained.n}, ${S.pretrained.steps} step)`;
    trainer = null; freshHistory(true); populateSelectors(); inspect(); drawAll();
  };
  $('m-init').onclick = () => {
    training = false; $('m-train').textContent = '▶ 学習';
    S.model = new AttentionModel({ ...S.pretrained.cfg, seed: (Math.random() * 1e9) | 0 });
    S.modelTag = 'ランダム初期化から学習';
    trainer = null; freshHistory(false); populateSelectors(); inspect(); drawAll();
  };
  $('m-lr').onchange = () => { if (trainer) trainer.opt.lr = +$('m-lr').value; };
  $('m-n').onchange = () => { if (trainer) { trainer.n = Math.max(5, Math.min(50, +$('m-n').value)); makeTrainerVal(); } };
  $('m-t').oninput = drawInspect;
  $('m-layer').onchange = drawInspect;
  $('m-param').onchange = drawInspect;
  $('m-map').addEventListener('click', (e) => {
    const r = $('m-map').getBoundingClientRect(), M = mapper(r.width, r.height);
    const [x, y] = M.inv(e.clientX - r.left, e.clientY - r.top);
    let b = -1, bd = 0.04; S.pts.forEach((p, i) => { const d = Math.hypot(p[0] - x, p[1] - y); if (d < bd) { bd = d; b = i; } });
    sel = b === sel ? -1 : b; drawInspect();
  });
  populateSelectors();
  onInstance(() => { sel = -1; $('m-t').value = 0; inspect(); if (visible('attn')) drawInspect(); });
}
function makeTrainerVal() {
  const n = trainer.n;
  val = Array.from({ length: 6 }, (_, s) => randomInstance(n, 9000 + s)).map((P) => { const D = distMatrix(P); return { P, D, ref: tourLength(A.localSearch(D, n, A.bestNearestNeighbor(D, n)), D, n) }; });
}
export function onShow() { if (!ins) inspect(); drawAll(); }
