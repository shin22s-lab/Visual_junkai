import { S, onInstance } from '../state.js';
import { tourLength, now } from '../core.js';
import * as A from '../algos.js';
import { SOM } from '../ml/som.js';
import { QLearner } from '../ml/qlearn.js';
import { prep, mapper, drawTour, drawCities, barChart, COLORS } from '../draw.js';

export const METHODS = [
  { key: 'nn', name: '最近傍法', type: 'アルゴリズム', desc: '都市0から貪欲に最近の未訪問都市へ' },
  { key: 'ls', name: '2-opt + Or-opt', type: 'アルゴリズム', desc: '最近傍法の解を局所最適まで改善' },
  { key: 'sa', name: '焼きなまし法', type: 'アルゴリズム', desc: '2-opt/挿入近傍, 幾何冷却' },
  { key: 'som', name: 'SOM', type: 'ML (教師なし)', desc: '学習時間込み (インスタンスごとに学習)' },
  { key: 'q', name: 'Q学習', type: 'ML (表形式RL)', desc: '学習時間込み (インスタンスごとに学習)' },
  { key: 'attn', name: 'Attention+RL', type: 'ML (深層RL)', desc: '事前学習済み・推論 (greedy) のみの時間' },
];
const $ = (id) => document.getElementById(id);
let results = {};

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
    case 'opt': tour = A.heldKarp(D, n); break;
  }
  return { tour, ms: now() - t0, len: tour ? tourLength(tour, D, n) : NaN };
}

function cards() {
  const g = $('c-grid'); g.innerHTML = '';
  const list = [...METHODS];
  if (S.n <= A.HK_MAX) list.push({ key: 'opt', name: '厳密解 (Held-Karp)', type: '参照', desc: S.n >= A.HK_HEAVY ? '⚠ O(n² 2ⁿ) — n=15〜20 は高負荷: 数秒・最大約50MB、計算中は画面が固まります' : 'O(n² 2ⁿ) 動的計画法' });
  for (const m of list) {
    const d = document.createElement('div'); d.className = 'card';
    d.innerHTML = `<div class="ttl"><span><span class="sw" style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${COLORS[m.key]};margin-right:6px"></span>${m.name}</span><span class="m" id="c-m-${m.key}">—</span></div><canvas id="c-cv-${m.key}"></canvas><div class="small" style="padding:4px">${m.type} · ${m.desc}</div>`;
    g.appendChild(d);
  }
  return list;
}

function drawCard(key) {
  const cv = $('c-cv-' + key); if (!cv) return;
  const { ctx, w, h } = prep(cv);
  const M = mapper(w, h, 10);
  const r = results[key];
  if (r?.tour) drawTour(ctx, M, S.pts, r.tour, { color: COLORS[key], width: 2 });
  drawCities(ctx, M, S.pts, { r: S.n > 80 ? 2 : 3 });
  if (r) $('c-m-' + key).textContent = `${r.len.toFixed(4)} · ${r.ms < 1 ? r.ms.toFixed(2) : r.ms.toFixed(0)} ms`;
}

function summary() {
  const keys = Object.keys(results);
  if (!keys.length) return;
  const best = Math.min(...keys.map((k) => results[k].len));
  const ref = results.opt ? results.opt.len : best;
  const rows = keys.map((k) => ({ k, ...results[k], m: METHODS.find((m) => m.key === k) || { name: '厳密解', type: '参照' } }))
    .sort((a, b) => a.len - b.len);
  $('c-table').innerHTML = `<tr><th>手法</th><th>種別</th><th>巡回長</th><th>${results.opt ? '最適との差' : '最良との差'}</th><th>時間 [ms]</th></tr>` +
    rows.map((r) => `<tr class="${r.len <= best + 1e-9 ? 'best' : ''}"><td><span class="sw" style="background:${COLORS[r.k]}"></span>${r.m.name}</td><td>${r.m.type}</td><td>${r.len.toFixed(4)}</td><td>${(100 * (r.len / ref - 1)).toFixed(2)}%</td><td>${r.ms < 1 ? r.ms.toFixed(2) : r.ms.toFixed(1)}</td></tr>`).join('');
  const order = METHODS.map((m) => m.key).filter((k) => results[k]);
  barChart($('c-bar'), order.map((k) => 100 * (results[k].len / ref - 1)), {
    title: `${results.opt ? '最適解' : '最良解'}に対する超過率 [%]  (n=${S.n}, seed=${S.seed})`,
    labels: order.map((k) => METHODS.find((m) => m.key === k).name), colors: order.map((k) => COLORS[k]), fmt: (v) => v.toFixed(1) + '%',
  });
  const tn = S.pretrained.n;
  $('c-note').innerHTML = `Attention モデル: ${S.modelTag}${S.n !== tn ? ` — 学習時の n=${tn} と異なる n=${S.n} への汎化として評価` : ''}。SOM・Q学習は毎回このインスタンス上で学習するので、時間は学習込み。Attention は多数のランダムインスタンスで事前に学習済みで、ここでは推論 1 回の時間のみ。`;
}

export async function runAll() {
  results = {};
  const list = cards();
  for (const m of list) {
    $('c-m-' + m.key).textContent = m.key === 'opt' && S.n >= A.HK_HEAVY ? '計算中… (高負荷)' : '計算中…';
    await new Promise((r) => setTimeout(r, 10));
    results[m.key] = solve(m.key);
    drawCard(m.key);
    summary();
  }
}

export function init() {
  $('c-run').onclick = runAll;
  onInstance(() => { results = {}; cards(); list(); $('c-table').innerHTML = ''; prep($('c-bar')); $('c-note').textContent = '「全手法を実行」を押すと計算します。'; if (document.getElementById('tab-compare').classList.contains('active')) runAll(); });
}
function list() { [...METHODS, { key: 'opt' }].forEach((m) => drawCard(m.key)); }
export function onShow() { list(); summary(); if (!Object.keys(results).length) runAll(); }
