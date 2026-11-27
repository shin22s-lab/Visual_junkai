// ベンチマークの共通部分 (ブラウザの Worker と Node の tools/bench.js の両方から使う)
//  - 1 インスタンスを全手法で解き、分枝限定法の最適解に対する超過率 [%] を返す
//  - 「統計的に十分か」の判定
import { randomInstance, distMatrix, tourLength, now } from './core.js?v=e869abac31';
import * as A from './algos.js?v=e869abac31';
import { SOM } from './ml/som.js?v=e869abac31';
import { QLearner } from './ml/qlearn.js?v=e869abac31';
import { branchAndBound } from './exact.js?v=e869abac31';

export const BENCH_METHODS = ['nn', 'ls', 'sa', 'som', 'q', 'attn'];
export const BENCH_NAMES = { nn: '最近傍法', ls: '2-opt+Or-opt', sa: '焼きなまし', som: 'SOM', q: 'Q学習', attn: 'Attention' };

/** インスタンスの seed (CLI とブラウザで同じ問題になるよう固定) */
export const benchSeed = (n, i) => 100000 + 1000 * n + i;

export function makeSolvers(model) {
  return {
    nn: (D, n) => A.nearestNeighbor(D, n, 0),
    ls: (D, n) => A.localSearch(D, n, A.nearestNeighbor(D, n, 0)),
    sa: (D, n) => A.simulatedAnnealing(D, n, A.nearestNeighbor(D, n, 0)),
    som: (D, n, P) => new SOM(P).run(),
    q: (D, n, P) => new QLearner(P).run(),
    attn: (D, n, P) => model.solve(P, 'greedy'),
  };
}

/** 1 インスタンス: gaps[k] = 100 (L_k / L_opt − 1) [%], ms[k] = 実行時間 */
export function runInstance(n, i, kind, solvers) {
  const P = randomInstance(n, benchSeed(n, i), kind), D = distMatrix(P);
  const gaps = {}, ms = {}, lens = {};
  let best = null, bestLen = Infinity;
  for (const k of BENCH_METHODS) {
    const t0 = now(); const t = solvers[k](D, n, P); ms[k] = now() - t0;
    lens[k] = tourLength(t, D, n);
    if (lens[k] < bestLen) { bestLen = lens[k]; best = t; }
  }
  const t0 = now();
  const opt = n <= 12 ? { len: tourLength(A.heldKarp(D, n), D, n) } : branchAndBound(D, n, { initTour: best });
  const optMs = now() - t0;
  for (const k of BENCH_METHODS) gaps[k] = Math.max(0, 100 * (lens[k] / opt.len - 1));
  return { gaps, ms, optMs };
}

/* ---------- 統計 ---------- */
const Z = 1.96; // 95% 信頼区間 (正規近似。N ≥ 30 を前提)

export function summarize(x) {
  const N = x.length;
  if (!N) return { N: 0, mean: NaN, sd: NaN, hw: NaN, optRate: NaN, max: NaN };
  const mean = x.reduce((a, b) => a + b, 0) / N;
  const sd = N > 1 ? Math.sqrt(x.reduce((a, b) => a + (b - mean) ** 2, 0) / (N - 1)) : 0;
  return { N, mean, sd, hw: (Z * sd) / Math.sqrt(N), optRate: x.filter((v) => v < 1e-7).length / N, max: Math.max(...x) };
}

/**
 * 「十分」の判定 (既定値はサイトの解説と同じ)
 *  (1) 精度:   各手法の平均超過率の 95% 信頼区間の半幅 ≤ max(epsAbs, epsRel × 平均)
 *  (2) 順位:   平均で隣り合う手法の対応のある差 (同じ問題での差) の 95% 信頼区間が
 *              0 を含まない (= 差がある) か、±delta の中に収まる (= 実用上同等) こと
 *  (3) N ≥ minN (正規近似のため)
 */
export function assess(raw, { epsAbs = 0.25, epsRel = 0.1, delta = 0.25, minN = 30 } = {}) {
  const ks = BENCH_METHODS.filter((k) => raw[k] && raw[k].length);
  const N = ks.length ? raw[ks[0]].length : 0;
  const S = Object.fromEntries(ks.map((k) => [k, summarize(raw[k])]));
  const precision = ks.map((k) => {
    const tol = Math.max(epsAbs, epsRel * S[k].mean);
    return { k, hw: S[k].hw, tol, ok: S[k].hw <= tol };
  });
  const order = ks.slice().sort((a, b) => S[a].mean - S[b].mean);
  const pairs = [];
  for (let i = 0; i + 1 < order.length; i++) {
    const a = order[i], b = order[i + 1];
    const d = raw[b].map((v, j) => v - raw[a][j]);
    const s = summarize(d), lo = s.mean - s.hw, hi = s.mean + s.hw;
    pairs.push({ a, b, diff: s.mean, lo, hi, verdict: lo > 0 ? 'diff' : lo >= -delta && hi <= delta ? 'equiv' : 'open' });
  }
  const sufficient = N >= minN && precision.every((p) => p.ok) && pairs.every((p) => p.verdict !== 'open');
  return { N, S, precision, pairs, order, sufficient };
}
