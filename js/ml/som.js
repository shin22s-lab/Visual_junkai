// 自己組織化マップ (Kohonen SOM, 1 次元リング) による TSP
//  M 個のニューロンをリング状に並べ、都市 x をランダムに提示 → 勝者 w* を探し
//  近傍関数 h_k = exp(-r(k,w*)^2 / (2σ^2)) (r はリング上の距離) で w_k += η h_k (x - w_k)
//  η, σ は幾何的に減衰。最終的に各都市の勝者ニューロン番号順に並べたものが巡回路。
import { mulberry32, distMatrix, tourLength } from '../core.js?v=ae5ea75e1e';

export class SOM {
  constructor(pts, { ratio = 3, iters = null, lr0 = 0.8, lr1 = 0.02, sigma0 = null, sigma1 = 0.6, seed = 1 } = {}) {
    this.pts = pts; this.n = pts.length; this.D = distMatrix(pts);
    this.M = Math.max(8, Math.round(ratio * this.n));
    this.T = iters ?? Math.max(4000, 250 * this.n);
    this.lr0 = lr0; this.lr1 = lr1;
    this.s0 = sigma0 ?? this.M / 8; this.s1 = sigma1;
    this.rng = mulberry32(seed);
    const cx = pts.reduce((s, p) => s + p[0], 0) / this.n, cy = pts.reduce((s, p) => s + p[1], 0) / this.n;
    this.W = new Float64Array(this.M * 2);
    for (let k = 0; k < this.M; k++) {
      const a = (2 * Math.PI * k) / this.M;
      this.W[2 * k] = cx + 0.08 * Math.cos(a) + 0.01 * (this.rng() - 0.5);
      this.W[2 * k + 1] = cy + 0.08 * Math.sin(a) + 0.01 * (this.rng() - 0.5);
    }
    this.it = 0;
    this.last = null;
    this.history = { it: [], tourLen: [], qerr: [], lr: [], sigma: [], ringLen: [] };
    this.winCount = new Float64Array(this.M);
  }
  get progress() { return this.it / this.T; }
  get lr() { return this.lr0 * Math.pow(this.lr1 / this.lr0, this.progress); }
  get sigma() { return this.s0 * Math.pow(this.s1 / this.s0, this.progress); }
  done() { return this.it >= this.T; }

  winner(x, y) {
    let b = -1, bd = Infinity;
    for (let k = 0; k < this.M; k++) { const dx = this.W[2 * k] - x, dy = this.W[2 * k + 1] - y, d = dx * dx + dy * dy; if (d < bd) { bd = d; b = k; } }
    return b;
  }

  step() {
    const i = Math.floor(this.rng() * this.n), [x, y] = this.pts[i];
    const w = this.winner(x, y), lr = this.lr, s = this.sigma, M = this.M;
    const h = new Float32Array(M);
    for (let k = 0; k < M; k++) {
      let r = Math.abs(k - w); r = Math.min(r, M - r);
      const hk = Math.exp(-(r * r) / (2 * s * s));
      h[k] = hk;
      if (hk < 1e-5) continue;
      this.W[2 * k] += lr * hk * (x - this.W[2 * k]);
      this.W[2 * k + 1] += lr * hk * (y - this.W[2 * k + 1]);
    }
    this.winCount[w] += 1;
    this.last = { city: i, winner: w, lr, sigma: s, h };
    this.it++;
  }

  /** 各都市の勝者ニューロン番号でソート → 巡回路 */
  assignment() { return this.pts.map(([x, y]) => this.winner(x, y)); }
  tour() {
    const a = this.assignment();
    return a.map((w, i) => [w, i]).sort((p, q) => p[0] - q[0] || p[1] - q[1]).map((p) => p[1]);
  }

  record() {
    const t = this.tour();
    const a = this.assignment();
    let q = 0; a.forEach((w, i) => { q += Math.hypot(this.W[2 * w] - this.pts[i][0], this.W[2 * w + 1] - this.pts[i][1]); });
    let ring = 0; for (let k = 0; k < this.M; k++) { const j = (k + 1) % this.M; ring += Math.hypot(this.W[2 * k] - this.W[2 * j], this.W[2 * k + 1] - this.W[2 * j + 1]); }
    const H = this.history;
    H.it.push(this.it); H.tourLen.push(tourLength(t, this.D, this.n)); H.qerr.push(q / this.n);
    H.lr.push(this.lr); H.sigma.push(this.sigma); H.ringLen.push(ring);
  }

  run() { while (!this.done()) this.step(); return this.tour(); }
}
