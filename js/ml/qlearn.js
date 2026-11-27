// 表形式 Q 学習 (1 インスタンス専用)
//  状態 s = 現在の都市, 行動 a = 次に行く未訪問都市, 報酬 r = -d(s,a)
//  最後の都市では帰路 -d(a, start) を加えて終端。
//  更新: Q(s,a) ← Q(s,a) + α [ r + γ max_{a'∈未訪問} Q(a,a') − Q(s,a) ]
//  注意: 「訪問済み集合」を状態に含めない近似 (状態数 n で済むが厳密にはマルコフでない)。
//        行動選択時に訪問済みをマスクすることで実行可能解だけを生成する。
import { mulberry32, distMatrix, tourLength } from '../core.js?v=e869abac31';

export class QLearner {
  constructor(pts, { alpha = 0.2, gamma = 0.9, eps0 = 1.0, epsMin = 0.02, episodes = null, start = 0, seed = 1, init = 'zero' } = {}) {
    this.pts = pts; this.n = pts.length; this.D = distMatrix(pts);
    const n = this.n;
    this.alpha = alpha; this.gamma = gamma; this.eps0 = eps0; this.epsMin = epsMin;
    this.E = episodes ?? Math.max(2000, 100 * n);
    this.start = start;
    this.rng = mulberry32(seed);
    this.Q = new Float64Array(n * n);
    if (init === 'dist') for (let i = 0; i < n * n; i++) this.Q[i] = -this.D[i];
    this.N = new Float64Array(n * n); // 訪問回数
    this.ep = 0;
    this.best = null; this.bestLen = Infinity;
    this.history = { epLen: [], greedyLen: [], td: [], eps: [], bestLen: [] };
    this.lastPath = null; this.lastTD = null;
  }
  get eps() { // 指数減衰で 70% 地点までに epsMin へ
    const k = Math.min(1, this.ep / (0.7 * this.E));
    return this.epsMin + (this.eps0 - this.epsMin) * Math.pow(0.01, k);
  }
  done() { return this.ep >= this.E; }

  argmaxUnvisited(s, vis) {
    const n = this.n; let b = -1, bv = -Infinity;
    for (let a = 0; a < n; a++) if (!vis[a] && this.Q[s * n + a] > bv) { bv = this.Q[s * n + a]; b = a; }
    return b;
  }

  episode() {
    const n = this.n, Q = this.Q, D = this.D, eps = this.eps;
    const vis = new Uint8Array(n);
    let s = this.start; vis[s] = 1;
    const path = [s], tds = [];
    for (let t = 1; t < n; t++) {
      let a;
      if (this.rng() < eps) { const cand = []; for (let k = 0; k < n; k++) if (!vis[k]) cand.push(k); a = cand[Math.floor(this.rng() * cand.length)]; }
      else a = this.argmaxUnvisited(s, vis);
      vis[a] = 1; path.push(a);
      const r = -D[s * n + a];
      let target;
      if (t === n - 1) target = r - D[a * n + this.start];
      else { const a2 = this.argmaxUnvisited(a, vis); target = r + this.gamma * Q[a * n + a2]; }
      const td = target - Q[s * n + a];
      Q[s * n + a] += this.alpha * td;
      this.N[s * n + a] += 1;
      tds.push(td);
      s = a;
    }
    this.ep++;
    const L = tourLength(path, D, n);
    if (L < this.bestLen) { this.bestLen = L; this.best = path.slice(); }
    this.lastPath = path; this.lastTD = tds;
    const H = this.history;
    H.epLen.push(L); H.td.push(tds.reduce((x, y) => x + Math.abs(y), 0) / tds.length); H.eps.push(eps); H.bestLen.push(this.bestLen);
    return L;
  }

  greedyTour() {
    const n = this.n, vis = new Uint8Array(n);
    let s = this.start; vis[s] = 1; const p = [s];
    for (let t = 1; t < n; t++) { const a = this.argmaxUnvisited(s, vis); vis[a] = 1; p.push(a); s = a; }
    return p;
  }
  recordGreedy() { this.history.greedyLen.push(tourLength(this.greedyTour(), this.D, this.n)); }

  /** 学習結果: 貪欲方策の巡回と学習中の最良巡回のうち短い方 */
  result() {
    const g = this.greedyTour();
    return tourLength(g, this.D, this.n) <= this.bestLen ? g : this.best;
  }
  run() { while (!this.done()) this.episode(); return this.result(); }
}
