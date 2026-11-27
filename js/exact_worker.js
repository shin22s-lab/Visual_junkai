// 厳密解を別スレッドで計算する Web Worker (画面を固めない)
//  mode 'hk' : Held-Karp DP (n ≤ 20)
//  mode 'bnb': 分枝限定法 (n 無制限, Boost mode)
// 進捗 (現在の最良巡回=上界, 下界, ノード数) を定期的に返す。中断は親側の terminate()。
import { distMatrix } from './core.js?v=9719cdd940';
import { heldKarp, nearestNeighbor, simulatedAnnealing } from './algos.js?v=9719cdd940';
import { branchAndBound } from './exact.js?v=9719cdd940';

self.onmessage = (e) => {
  const { pts, mode, initTour } = e.data;
  const n = pts.length, D = distMatrix(pts);
  const t0 = Date.now();
  if (mode === 'hk') {
    const tour = heldKarp(D, n);
    self.postMessage({ type: 'done', tour, optimal: true, ms: Date.now() - t0 });
    return;
  }
  // 初期上界: 焼きなまし解と、呼び出し側が渡した最良巡回の短い方
  let init = simulatedAnnealing(D, n, nearestNeighbor(D, n, 0));
  const L = (t) => t.reduce((s, c, i) => s + D[c * n + t[(i + 1) % n]], 0);
  if (initTour && initTour.length === n && L(initTour) < L(init)) init = initTour;
  const r = branchAndBound(D, n, {
    initTour: init,
    onProgress: (p) => self.postMessage({ type: 'progress', ...p }),
  });
  self.postMessage({ type: 'done', tour: r.tour, optimal: r.optimal, lb: r.lb, rootLB: r.rootLB, nodes: r.nodes, ms: Date.now() - t0 });
};
