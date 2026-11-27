import { S, onInstance } from '../state.js?v=e869abac31';
import { tourLength, now } from '../core.js?v=e869abac31';
import * as A from '../algos.js?v=e869abac31';
import { SOM } from '../ml/som.js?v=e869abac31';
import { QLearner } from '../ml/qlearn.js?v=e869abac31';
import { prep, mapper, drawTour, drawCities, barChart, COLORS } from '../draw.js?v=e869abac31';

export const METHODS = [
  { key: 'nn', name: '最近傍法', type: 'アルゴリズム (学習なし)', desc: '都市0から貪欲に最近の未訪問都市へ' },
  { key: 'ls', name: '2-opt + Or-opt', type: 'アルゴリズム (学習なし)', desc: '最近傍法の解を局所最適まで改善' },
  { key: 'sa', name: '焼きなまし法', type: 'アルゴリズム (学習なし)', desc: '2-opt/挿入近傍, 幾何冷却' },
  { key: 'som', name: 'SOM', type: '問題ごとに学習 (教師なし)', desc: 'この 1 問の都市配置に当てはめる。時間は学習込み' },
  { key: 'q', name: 'Q学習', type: '問題ごとに学習 (表形式RL)', desc: 'この 1 問専用の Q 表を作る。時間は学習込み' },
  { key: 'attn', name: 'Attention+RL', type: '事前学習して使い回し (深層RL)', desc: '多数の問題で学習済み。時間は推論 (greedy) 1 回のみ' },
];
const $ = (id) => document.getElementById(id);
let results = {};
let runId = 0;          // 実行ごとに増やし、古い実行の結果を捨てる
let worker = null;      // 厳密解の Web Worker
let exactLive = null;   // 計算中の厳密解の進捗 {ub, lb, nodes, ms, tour}

const boost = () => $('c-boost').checked;
const exactMode = () => (S.n <= A.HK_MAX ? 'hk' : boost() ? 'bnb' : 'skip');

function solve(key) {
  const { D, n, pts } = S;
  const t0 = now();
  let tour;
  switch (key) {
    case 'nn': tour = A.nearestNeighbor(D, n, 0); break;
    case 'ls': tour = A.localSearch(D, n, A.nearestNeighbor(D, n, 0)); break;
    case 'sa': tour = A.simulatedAnnealing(D, n, A.nearestNeighbor(D, n, 0)); break;
    case 'som': tour = new SOM(pts).run(); break;
    case 'q': tour = new QLearner(pts).run(); break;
    case 'attn': tour = S.model.solve(pts, 'greedy'); break;
  }
  return { tour, ms: now() - t0, len: tourLength(tour, D, n) };
}

function optCardDesc() {
  const m = exactMode();
  if (m === 'hk') return S.n >= A.HK_HEAVY ? '⚠ Held-Karp O(n²2ⁿ) — n=15〜20 は高負荷 (数秒・最大約50MB)' : 'Held-Karp 動的計画法 O(n²2ⁿ)';
  if (m === 'bnb') return '⚡ Boost: 分枝限定法 + 1-tree 下界。n が大きいと数分以上かかることがある';
  return `n=${S.n} > ${A.HK_MAX} のため省略 — 上の「Boost mode」をオンにすると分枝限定法で計算します`;
}

function cards() {
  const g = $('c-grid'); g.innerHTML = '';
  const list = [...METHODS, { key: 'opt', name: exactMode() === 'bnb' ? '厳密解 (分枝限定法)' : '厳密解 (Held-Karp)', type: '参照', desc: optCardDesc() }];
  for (const m of list) {
    const d = document.createElement('div'); d.className = 'card' + (m.key === 'opt' && exactMode() === 'skip' ? ' muted' : '');
    d.innerHTML = `<div class="ttl"><span><span class="sw" style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${COLORS[m.key]};margin-right:6px"></span>${m.name}</span><span class="m" id="c-m-${m.key}">—</span></div><canvas id="c-cv-${m.key}"></canvas><div class="small" style="padding:4px" id="c-d-${m.key}">${m.type} · ${m.desc}</div>`;
    g.appendChild(d);
  }
}

function drawCard(key) {
  const cv = $('c-cv-' + key); if (!cv) return;
  const { ctx, w, h } = prep(cv);
  const M = mapper(w, h, 10);
  const r = results[key] || (key === 'opt' ? exactLive : null);
  if (r?.tour) drawTour(ctx, M, S.pts, r.tour, { color: COLORS[key], width: 2, dash: key === 'opt' && !results.opt ? [5, 4] : null });
  drawCities(ctx, M, S.pts, { r: S.n > 80 ? 2 : 3 });
  const lab = $('c-m-' + key);
  if (lab && results[key]) { const x = results[key]; lab.textContent = `${x.len.toFixed(4)} · ${x.ms < 1 ? x.ms.toFixed(2) : x.ms.toFixed(0)} ms${key === 'opt' && !x.optimal ? ' (打切り)' : ''}`; }
}

function summary() {
  const keys = Object.keys(results);
  if (!keys.length) return;
  const proven = results.opt && results.opt.optimal;
  const best = Math.min(...keys.map((k) => results[k].len));
  const ref = proven ? results.opt.len : best;
  const nameOf = (k) => (k === 'opt' ? (proven ? '厳密解' : '分枝限定法 (打切り・未証明)') : METHODS.find((m) => m.key === k).name);
  const typeOf = (k) => (k === 'opt' ? '参照' : METHODS.find((m) => m.key === k).type);
  const rows = keys.map((k) => ({ k, ...results[k] })).sort((a, b) => a.len - b.len);
  $('c-table').innerHTML = `<tr><th>手法</th><th>種別</th><th>巡回長</th><th>${proven ? '最適との差' : '最良との差'}</th><th>時間 [ms]</th></tr>` +
    rows.map((r) => `<tr class="${r.len <= best + 1e-9 ? 'best' : ''}"><td><span class="sw" style="background:${COLORS[r.k]}"></span>${nameOf(r.k)}</td><td>${typeOf(r.k)}</td><td>${r.len.toFixed(4)}</td><td>${(100 * (r.len / ref - 1)).toFixed(2)}%</td><td>${r.ms < 1 ? r.ms.toFixed(2) : r.ms.toFixed(1)}</td></tr>`).join('');
  const order = METHODS.map((m) => m.key).filter((k) => results[k]);
  barChart($('c-bar'), order.map((k) => 100 * (results[k].len / ref - 1)), {
    title: `${proven ? '最適解' : '最良解'}に対する超過率 [%]  (n=${S.n}, seed=${S.seed})`,
    labels: order.map((k) => METHODS.find((m) => m.key === k).name), colors: order.map((k) => COLORS[k]), fmt: (v) => v.toFixed(1) + '%',
  });
  const tn = S.pretrained.n;
  let note = `Attention モデル: ${S.modelTag}${S.n !== tn ? ` — 学習時の n=${tn} と異なる n=${S.n} への汎化として評価` : ''}。SOM・Q学習は「問題ごとに学習」(この 1 問にゼロから当てはめる反復最適化) なので時間は学習込み。Attention は「事前学習して使い回し」で、新しい問題は推論 1 回で解くので時間は推論のみ。`;
  if (results.opt && !proven) note += ` 分枝限定法は打ち切ったため最適性は未証明。証明済みの下界は ${results.opt.lb.toFixed(4)} で、真の最適解はこれ以上・${results.opt.len.toFixed(4)} 以下。`;
  $('c-note').textContent = note;
}

function stopWorker() { if (worker) { worker.terminate(); worker = null; } $('c-stop').hidden = true; }

/** 厳密解を Web Worker で計算 (画面を固めない)。Promise は完了・中断・別実行への切替で解決 */
function runExact(id) {
  const mode = exactMode();
  const lab = $('c-m-opt');
  if (mode === 'skip') { if (lab) lab.textContent = '省略'; drawCard('opt'); return Promise.resolve(); }
  return new Promise((resolve) => {
    stopWorker();
    exactLive = null;
    const t0 = now();
    worker = new Worker(new URL('../exact_worker.js?v=e869abac31', import.meta.url), { type: 'module' });
    $('c-stop').hidden = mode !== 'bnb';
    if (lab) lab.textContent = mode === 'hk' && S.n >= A.HK_HEAVY ? '計算中… (高負荷)' : '計算中…';
    const finish = (res) => { if (id === runId && res) { results.opt = res; drawCard('opt'); summary(); } stopWorker(); resolve(); };
    worker.onmessage = (e) => {
      if (id !== runId) { stopWorker(); return resolve(); }
      const m = e.data;
      if (m.type === 'progress') {
        exactLive = m;
        const gap = 100 * (m.ub / m.lb - 1);
        if ($('c-m-opt')) $('c-m-opt').textContent = `探索中 ${(m.ms / 1000).toFixed(1)}s`;
        if ($('c-d-opt')) $('c-d-opt').innerHTML = `⚡ 上界 ${m.ub.toFixed(4)} / 根の下界 ${m.lb.toFixed(4)} (差 ≤ ${gap.toFixed(2)}%) / ノード ${m.nodes.toLocaleString()} — 破線 = 現在の最良巡回`;
        drawCard('opt');
      } else if (m.type === 'done') {
        const len = tourLength(m.tour, S.D, S.n);
        if (mode === 'bnb' && $('c-d-opt')) $('c-d-opt').innerHTML = `⚡ 分枝限定法: 最適性を証明 (ノード ${m.nodes.toLocaleString()}, 根の下界 ${m.rootLB.toFixed(4)})`;
        finish({ tour: m.tour, len, ms: now() - t0, optimal: true, lb: len });
      }
    };
    worker.onerror = (err) => { if ($('c-m-opt')) $('c-m-opt').textContent = 'エラー'; console.error(err); finish(null); };
    // 中断ボタン: 直近の進捗 (最良巡回と下界) を結果として残す
    $('c-stop').onclick = () => {
      const p = exactLive;
      if ($('c-d-opt') && p) $('c-d-opt').innerHTML = `⏹ 打切り: 最適性は未証明。真の最適解は ${p.lb.toFixed(4)} 以上・${p.ub.toFixed(4)} 以下 (ノード ${p.nodes.toLocaleString()})`;
      finish(p ? { tour: p.tour, len: tourLength(p.tour, S.D, S.n), ms: now() - t0, optimal: false, lb: p.lb } : null);
    };
    // 初期上界: 6 手法のうち最短の巡回を渡す (打ち切っても他手法より悪くならない)
    let init = null;
    for (const k of Object.keys(results)) if (results[k].tour && (!init || results[k].len < init.len)) init = results[k];
    worker.postMessage({ pts: S.pts, mode, initTour: init ? init.tour : null });
  });
}

export async function runAll() {
  const id = ++runId;
  stopWorker();
  results = {}; exactLive = null;
  cards();
  for (const m of METHODS) {
    $('c-m-' + m.key).textContent = '計算中…';
    await new Promise((r) => setTimeout(r, 10));
    if (id !== runId) return; // 途中でインスタンスが変わったら古い実行は破棄
    results[m.key] = solve(m.key);
    drawCard(m.key);
    summary();
  }
  if (id !== runId) return;
  await runExact(id);
}

export function init() {
  $('c-run').onclick = runAll;
  $('c-boost').onchange = () => { if (document.getElementById('tab-compare').classList.contains('active')) runAll(); };
  onInstance(() => {
    runId++; stopWorker(); results = {}; exactLive = null;
    cards(); list(); $('c-table').innerHTML = ''; prep($('c-bar'));
    $('c-note').textContent = '「全手法を実行」を押すと計算します。';
    if (document.getElementById('tab-compare').classList.contains('active')) runAll();
  });
}
function list() { [...METHODS, { key: 'opt' }].forEach((m) => drawCard(m.key)); }
export function onShow() { list(); summary(); if (!Object.keys(results).length) runAll(); }
