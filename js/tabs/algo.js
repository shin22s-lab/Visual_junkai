import { S, onInstance, visible } from '../state.js?v=ae5ea75e1e';
import * as A from '../algos.js?v=ae5ea75e1e';
import { tourLength } from '../core.js?v=ae5ea75e1e';
import { prep, mapper, drawTour, drawCities, edge, lineChart, barChart, COLORS } from '../draw.js?v=ae5ea75e1e';

const $ = (id) => document.getElementById(id);
let trace = [], frame = 0, playing = false, method = 'nn', raf = 0;

const EXPLAIN = {
  nn: `<h3>① 最近傍法 (Nearest Neighbor)</h3>
<p>現在地から未訪問の都市のうち最も近いものへ移動、を繰り返す。計算量 O(n²)、コードは十数行で最も実装が容易。
ただし終盤に遠くの取り残された都市へ戻る長い辺が出やすく、一様ランダム配置では最適より平均 20〜25% 程度長くなると言われる。</p>
<pre>tour = [0]; while 未訪問あり: tour.push( argmin_{j 未訪問} d(last, j) )</pre>`,
  ls: `<h3>② 2-opt + Or-opt 局所探索</h3>
<p><b>2-opt</b>: 辺 (a,b),(c,d) を外して (a,c),(b,d) に張り替える（区間 b…c を反転）。交差する 2 辺は必ずこれで解消される。
<b>Or-opt</b>: 長さ 1〜3 の連続区間を切り出し、向きも含めて別の辺の間へ挿入する。どちらも改善がなくなった時点が局所最適。</p>
<pre>Δ(2-opt) = d(a,c) + d(b,d) − d(a,b) − d(c,d) < 0 なら採用</pre>
<p>赤破線 = 外す辺、緑 = 新しく張る辺。最近傍法の解から始め、実用上は数 % 以内まで改善することが多い。</p>`,
  sa: `<h3>③ 焼きなまし法 (Simulated Annealing)</h3>
<p>ランダムに 2-opt 反転または 1 都市挿入を提案し、改善なら必ず、悪化 Δ>0 でも確率 exp(−Δ/T) で受理する。
温度 T を幾何的に下げていくと、序盤は悪化も受け入れて局所最適から脱出し、終盤はほぼ純粋な降下法になる。</p>
<pre>T_{k+1} = α T_k,  α = (T_end / T_0)^{1/iters},  T_0 = 0.4 × 平均辺長</pre>
<p>橙 = 現在の解（悪化も受け入れて揺れる）、白破線 = これまでの最良解。下のグラフで温度と受理率が同時に下がっていく様子が見える。</p>`,
};

function compute() {
  const { D, n } = S;
  trace = [];
  method = $('a-method').value;
  const nn = A.nearestNeighbor(D, n, 0, method === 'nn' ? trace : null);
  if (method === 'ls') A.localSearch(D, n, nn, trace);
  if (method === 'sa') A.simulatedAnnealing(D, n, nn, {}, trace);
  frame = 0;
  $('a-scrub').max = trace.length - 1; $('a-scrub').value = 0;
  $('a-explain').innerHTML = EXPLAIN[method];
}

function draw() {
  if (!trace.length) return;
  const f = trace[frame], { pts, D, n } = S;
  const { ctx, w, h } = prep($('a-map'));
  const M = mapper(w, h);
  if (method === 'nn') {
    drawTour(ctx, M, pts, f.tour, { color: COLORS.nn, width: 2.2, closed: !!f.closed });
    if (f.to !== undefined) {
      // 候補 (未訪問) への距離を薄く表示
      const vis = new Set(f.tour);
      for (let j = 0; j < n; j++) if (!vis.has(j)) edge(ctx, M, pts[f.from], pts[j], '#ffffff', 1, 0.08);
      edge(ctx, M, pts[f.from], pts[f.to], '#ffd60a', 2.5, 1, [5, 4]);
    }
  } else if (method === 'ls') {
    drawTour(ctx, M, pts, f.tour, { color: COLORS.ls, width: 2.2 });
    if (f.removed) f.removed.forEach(([a, b]) => edge(ctx, M, pts[a], pts[b], '#ff5d73', 2.5, 0.9, [5, 4]));
    if (f.added) f.added.forEach(([a, b]) => edge(ctx, M, pts[a], pts[b], '#57e389', 3, 1));
  } else {
    drawTour(ctx, M, pts, f.best, { color: '#ffffff', width: 1.2, alpha: 0.6, dash: [4, 4] });
    drawTour(ctx, M, pts, f.tour, { color: COLORS.sa, width: 2 });
  }
  const hl = method === 'ls' && f.moved ? new Set(f.moved) : null;
  drawCities(ctx, M, pts, { r: n > 80 ? 2.2 : 3.2, highlight: hl, labels: n <= 30 });
  const L = f.len ?? tourLength(f.tour, D, n);
  $('a-note').textContent = `[${frame + 1}/${trace.length}] ${f.note || ''}   長さ=${L.toFixed(4)}`;
  charts();
}

function charts() {
  const { D, n } = S;
  const upto = trace.slice(0, frame + 1);
  if (method === 'nn') {
    const steps = trace.filter((t) => t.to !== undefined);
    const ds = steps.map((t) => D[t.from * n + t.to]);
    barChart($('a-chart1'), ds, { title: '各ステップで選んだ辺の長さ (終盤に長い辺が出やすい)', colors: ds.map((_, i) => (i <= frame ? COLORS.nn : '#33395a')), highlight: Math.min(frame, ds.length - 1) });
    const cum = []; let s = 0; upto.forEach((t) => { if (t.to !== undefined) { s += D[t.from * n + t.to]; cum.push(s); } });
    lineChart($('a-chart2'), [{ name: '累積長', data: cum, color: COLORS.nn }], { title: '経路長の累積' });
  } else if (method === 'ls') {
    lineChart($('a-chart1'), [{ name: '巡回長', data: upto.map((t) => t.len), color: COLORS.ls }], { title: '改善ごとの巡回長' });
    const k2 = upto.filter((t) => t.removed).length, ko = upto.filter((t) => t.moved).length;
    barChart($('a-chart2'), [k2, ko], { title: '適用した近傍操作の回数', labels: ['2-opt', 'Or-opt'], colors: [COLORS.ls, '#57e389'], fmt: (v) => String(v) });
  } else {
    lineChart($('a-chart1'), [{ name: '現在', data: upto.map((t) => t.len), color: COLORS.sa }, { name: '最良', data: upto.map((t) => t.bestLen), color: '#ffffff' }], { title: '巡回長 (現在 / 最良)' });
    lineChart($('a-chart2'), [{ name: '温度 T', data: upto.map((t) => t.T), color: '#ff7b54' }, { name: '受理率', data: upto.map((t) => Math.max(1e-4, t.accRate)), color: '#7aa2f7' }], { title: '温度と受理率 (対数軸)', logY: true });
  }
}

function loop() {
  clearTimeout(raf);
  if (!playing || !visible('algo')) return;
  const sp = +$('a-speed').value; // 1..60
  const step = method === 'sa' ? Math.ceil(sp / 6) : sp > 50 ? sp - 49 : 1;
  frame = Math.min(trace.length - 1, frame + step);
  $('a-scrub').value = frame;
  draw();
  if (frame >= trace.length - 1) { playing = false; return; }
  raf = setTimeout(loop, method === 'sa' ? 16 : Math.max(16, 420 - 7 * sp));
}

export function init() {
  $('a-run').onclick = () => { compute(); playing = true; draw(); loop(); };
  $('a-pause').onclick = () => { playing = !playing; if (playing) loop(); };
  $('a-scrub').oninput = () => { playing = false; frame = +$('a-scrub').value; draw(); };
  $('a-method').onchange = () => { compute(); draw(); };
  onInstance(() => { compute(); if (visible('algo')) draw(); });
}
export function onShow() { if (!trace.length) compute(); draw(); }
