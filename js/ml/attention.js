// Attention Model (Kool et al. 2019 を簡略化) + REINFORCE (サンプル平均ベースライン, POMO 風)
//  エンコーダ: 線形埋め込み → [自己注意 (1ヘッド) + 残差 → FF(ReLU) + 残差] × L 層
//  デコーダ : 文脈 [平均埋め込み; 最初の都市; 直前の都市] → クエリ q
//             ポインタ logit u_j = C · tanh(q·k_j / √d)  (訪問済みはマスク)
import * as AD from './autodiff.js?v=9719cdd940';
import { mulberry32, distMatrix, tourLength } from '../core.js?v=9719cdd940';

export class AttentionModel {
  constructor({ d = 32, ff = 64, layers = 2, C = 10, seed = 1 } = {}) {
    const rng = mulberry32(seed);
    this.cfg = { d, ff, layers, C, seed };
    const P = (r, c, name, s) => AD.param(r, c, rng, s, name);
    this.We = P(2, d, 'W_embed'); this.be = P(1, d, 'b_embed', 0.0);
    this.L = [];
    for (let l = 0; l < layers; l++) {
      this.L.push({
        Wq: P(d, d, `L${l}.W_Q`), Wk: P(d, d, `L${l}.W_K`), Wv: P(d, d, `L${l}.W_V`),
        W1: P(d, ff, `L${l}.FF_W1`), b1: P(1, ff, `L${l}.FF_b1`, 0.0),
        W2: P(ff, d, `L${l}.FF_W2`), b2: P(1, d, `L${l}.FF_b2`, 0.0),
      });
    }
    this.Wc = P(3 * d, d, 'Dec.W_ctx');
    this.Wkd = P(d, d, 'Dec.W_K');
    this.vFirst = P(1, d, 'Dec.v_first', 1.0);
    this.vLast = P(1, d, 'Dec.v_last', 1.0);
  }
  params() {
    const ps = [this.We, this.be];
    for (const l of this.L) ps.push(l.Wq, l.Wk, l.Wv, l.W1, l.b1, l.W2, l.b2);
    ps.push(this.Wc, this.Wkd, this.vFirst, this.vLast);
    return ps;
  }
  nParams() { return this.params().reduce((s, p) => s + p.d.length, 0); }

  /** エンコーダ。viz=true なら各層の注意行列・埋め込みを返す */
  encode(pts, viz = false) {
    const n = pts.length, d = this.cfg.d;
    const X = new AD.T(n, 2, Float32Array.from(pts.flat()));
    let H = AD.addBias(AD.matmul(X, this.We), this.be);
    const vz = viz ? { attn: [], H: [H.d.slice()] } : null;
    for (const l of this.L) {
      const Q = AD.matmul(H, l.Wq), K = AD.matmul(H, l.Wk), V = AD.matmul(H, l.Wv);
      const A = AD.softmaxRows(AD.scale(AD.matmulBT(Q, K), 1 / Math.sqrt(d)));
      const H1 = AD.add(H, AD.matmul(A, V));
      const F = AD.relu(AD.addBias(AD.matmul(H1, l.W1), l.b1));
      H = AD.add(H1, AD.addBias(AD.matmul(F, l.W2), l.b2));
      if (vz) { vz.attn.push(A.d.slice()); vz.H.push(H.d.slice()); vz.lastFF = F.d.slice(); }
    }
    const Kd = AD.matmul(H, this.Wkd);
    const hbar = AD.meanRows(H);
    return { H, Kd, hbar, n, vz };
  }

  /** 1 本の巡回をデコード。mode: 'sample' | 'greedy'。logp の和 (テンソル) と各ステップの確率を返す */
  decode(enc, mode, rng, keepProbs = false) {
    const { H, Kd, hbar, n } = enc, d = this.cfg.d, C = this.cfg.C;
    const mask = new Uint8Array(n).fill(1);
    const tour = [], lps = [], probs = keepProbs ? [] : null;
    let first = -1, last = -1, ent = 0;
    for (let t = 0; t < n; t++) {
      const ctx = AD.concat([hbar, t === 0 ? this.vFirst : AD.row(H, first), t === 0 ? this.vLast : AD.row(H, last)]);
      const q = AD.matmul(ctx, this.Wc);
      const u = AD.scale(AD.tanh(AD.scale(AD.matmulBT(q, Kd), 1 / Math.sqrt(d))), C);
      const lp = AD.logSoftmaxMasked(u, mask);
      let j = -1;
      const p = new Float32Array(n);
      for (let k = 0; k < n; k++) if (mask[k]) { p[k] = Math.exp(lp.d[k]); ent -= p[k] * lp.d[k]; }
      if (mode === 'greedy') { let b = -1; for (let k = 0; k < n; k++) if (mask[k] && p[k] > b) { b = p[k]; j = k; } }
      else { let r = rng(), acc = 0; for (let k = 0; k < n; k++) if (mask[k]) { acc += p[k]; j = k; if (r <= acc) break; } }
      if (probs) probs.push({ p, logits: u.d.slice(), chosen: j });
      lps.push(AD.pick(lp, j));
      tour.push(j); mask[j] = 0;
      if (t === 0) first = j;
      last = j;
    }
    return { tour, logp: AD.sumScalars(lps), probs, entropy: ent / n };
  }

  /** 推論 (勾配なし) */
  solve(pts, mode = 'greedy', samples = 1, seed = 1) {
    return AD.noGrad(() => {
      const D = distMatrix(pts), n = pts.length, rng = mulberry32(seed);
      const enc = this.encode(pts);
      let best = null, bl = Infinity;
      for (let s = 0; s < samples; s++) {
        const r = this.decode(enc, s === 0 ? 'greedy' : mode, rng);
        const L = tourLength(r.tour, D, n);
        if (L < bl) { bl = L; best = r.tour; }
      }
      return best;
    });
  }

  /** 可視化用: 注意行列・埋め込み・各ステップのポインタ確率 */
  inspect(pts) {
    return AD.noGrad(() => {
      const enc = this.encode(pts, true);
      const dec = this.decode(enc, 'greedy', null, true);
      return { ...enc.vz, steps: dec.probs, tour: dec.tour, entropy: dec.entropy, d: this.cfg.d };
    });
  }

  toJSON() { return { cfg: this.cfg, params: this.params().map((p) => ({ name: p.name, r: p.r, c: p.c, d: Array.from(p.d, (x) => +x.toFixed(5)) })) }; }
  load(obj) {
    const ps = this.params();
    obj.params.forEach((q, k) => { if (ps[k].d.length === q.d.length) ps[k].d.set(q.d); });
  }
}

/** REINFORCE トレーナー */
export class Trainer {
  constructor(model, { n = 20, batch = 8, samples = 8, lr = 1e-3, seed = 123 } = {}) {
    this.model = model; this.n = n; this.batch = batch; this.samples = samples;
    this.rng = mulberry32(seed);
    this.opt = new AD.Adam(model.params(), lr);
    this.step = 0;
    this.history = { loss: [], meanLen: [], bestLen: [], entropy: [], gnorm: [], valGreedy: [] };
    this.lastBatch = null;
  }
  randomPts(n) { const p = []; for (let i = 0; i < n; i++) p.push([this.rng(), this.rng()]); return p; }

  /** 1 勾配ステップ。loss = (1/BK) Σ (L - b) log π(τ) */
  trainStep() {
    const m = this.model, B = this.batch, K = this.samples, n = this.n;
    this.opt.zero();
    let lossSum = 0, lenSum = 0, bestSum = 0, entSum = 0;
    let snapshot = null;
    for (let b = 0; b < B; b++) {
      const pts = this.randomPts(n), D = distMatrix(pts);
      const enc = m.encode(pts);
      const rolls = [];
      for (let k = 0; k < K; k++) {
        const r = m.decode(enc, 'sample', this.rng);
        r.len = tourLength(r.tour, D, n);
        rolls.push(r);
      }
      const base = rolls.reduce((s, r) => s + r.len, 0) / K;   // ベースライン = 同一インスタンスの K サンプル平均
      const adv = rolls.map((r) => r.len - base);              // 正 = 平均より悪い → 確率を下げる
      const loss = AD.sumScalars(rolls.map((r) => r.logp), adv.map((a) => a / (B * K)));
      lossSum += loss.d[0];
      AD.backward(loss, 1);
      lenSum += base; bestSum += Math.min(...rolls.map((r) => r.len));
      entSum += rolls.reduce((s, r) => s + r.entropy, 0) / K;
      if (b === 0) snapshot = { pts, tours: rolls.map((r) => r.tour), lens: rolls.map((r) => r.len), adv, base };
    }
    const g = this.opt.step(1.0);
    this.step++;
    const h = this.history;
    h.loss.push(lossSum); h.meanLen.push(lenSum / B); h.bestLen.push(bestSum / B);
    h.entropy.push(entSum / B); h.gnorm.push(g.total);
    this.lastBatch = snapshot; this.lastGrad = g;
    return { loss: lossSum, meanLen: lenSum / B, gnorm: g.total };
  }
}
