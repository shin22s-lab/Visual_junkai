// 極小の逆伝播 (reverse-mode autodiff) ライブラリ
// 2 次元テンソル (r×c, Float32Array 行優先) のみ。演算はテープに記録し、逆順に勾配を流す。
// ブラックボックス化を避けるため外部ライブラリ (TF.js 等) は使わず、全演算をここに明示する。

let TAPE = [];
let RECORD = true;

export class T {
  constructor(r, c, d) {
    this.r = r; this.c = c;
    this.d = d || new Float32Array(r * c);
    this.g = null;      // 勾配 ∂L/∂this
    this.back = null;   // 逆伝播関数
    this.name = '';
  }
  grad() { if (!this.g) this.g = new Float32Array(this.r * this.c); return this.g; }
  get(i, j) { return this.d[i * this.c + j]; }
}

export function noGrad(fn) { const p = RECORD; RECORD = false; try { return fn(); } finally { RECORD = p; } }
function out(r, c, back) { const t = new T(r, c); if (RECORD) { t.back = back; TAPE.push(t); } return t; }
export function resetTape() { TAPE = []; }
export function tapeSize() { return TAPE.length; }

/** root の勾配を seed とし、テープを逆順に辿る */
export function backward(root, seed = 1) {
  root.grad().fill(seed);
  for (let k = TAPE.length - 1; k >= 0; k--) { const t = TAPE[k]; if (t.g && t.back) t.back(t.g); }
  TAPE = [];
}

/* ===== 演算 ===== */
export function matmul(A, B) { // [r,k]·[k,c]
  const r = A.r, K = A.c, c = B.c;
  const o = out(r, c, (g) => {
    const gA = A.grad(), gB = B.grad();
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) {
      const gv = g[i * c + j]; if (gv === 0) continue;
      for (let k = 0; k < K; k++) { gA[i * K + k] += gv * B.d[k * c + j]; gB[k * c + j] += gv * A.d[i * K + k]; }
    }
  });
  const od = o.d, a = A.d, b = B.d;
  for (let i = 0; i < r; i++) for (let k = 0; k < K; k++) {
    const av = a[i * K + k]; if (av === 0) continue;
    for (let j = 0; j < c; j++) od[i * c + j] += av * b[k * c + j];
  }
  return o;
}

export function matmulBT(A, B) { // A[r,k] · B[c,k]^T → [r,c]
  const r = A.r, K = A.c, c = B.r;
  const o = out(r, c, (g) => {
    const gA = A.grad(), gB = B.grad();
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) {
      const gv = g[i * c + j]; if (gv === 0) continue;
      for (let k = 0; k < K; k++) { gA[i * K + k] += gv * B.d[j * K + k]; gB[j * K + k] += gv * A.d[i * K + k]; }
    }
  });
  for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) {
    let s = 0; for (let k = 0; k < K; k++) s += A.d[i * K + k] * B.d[j * K + k];
    o.d[i * c + j] = s;
  }
  return o;
}

export function add(A, B) {
  const o = out(A.r, A.c, (g) => { const gA = A.grad(), gB = B.grad(); for (let i = 0; i < g.length; i++) { gA[i] += g[i]; gB[i] += g[i]; } });
  for (let i = 0; i < o.d.length; i++) o.d[i] = A.d[i] + B.d[i];
  return o;
}

export function addBias(A, b) { // b: [1,c] を各行へ
  const c = A.c;
  const o = out(A.r, c, (g) => { const gA = A.grad(), gb = b.grad(); for (let i = 0; i < g.length; i++) { gA[i] += g[i]; gb[i % c] += g[i]; } });
  for (let i = 0; i < o.d.length; i++) o.d[i] = A.d[i] + b.d[i % c];
  return o;
}

export function relu(A) {
  const o = out(A.r, A.c, (g) => { const gA = A.grad(); for (let i = 0; i < g.length; i++) if (A.d[i] > 0) gA[i] += g[i]; });
  for (let i = 0; i < o.d.length; i++) o.d[i] = A.d[i] > 0 ? A.d[i] : 0;
  return o;
}

export function tanh(A) {
  const o = out(A.r, A.c, (g) => { const gA = A.grad(); for (let i = 0; i < g.length; i++) gA[i] += g[i] * (1 - o.d[i] * o.d[i]); });
  for (let i = 0; i < o.d.length; i++) o.d[i] = Math.tanh(A.d[i]);
  return o;
}

export function scale(A, s) {
  const o = out(A.r, A.c, (g) => { const gA = A.grad(); for (let i = 0; i < g.length; i++) gA[i] += s * g[i]; });
  for (let i = 0; i < o.d.length; i++) o.d[i] = s * A.d[i];
  return o;
}

export function meanRows(A) { // → [1,c]
  const r = A.r, c = A.c;
  const o = out(1, c, (g) => { const gA = A.grad(); for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) gA[i * c + j] += g[j] / r; });
  for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) o.d[j] += A.d[i * c + j] / r;
  return o;
}

export function row(A, i) {
  const c = A.c;
  const o = out(1, c, (g) => { const gA = A.grad(); for (let j = 0; j < c; j++) gA[i * c + j] += g[j]; });
  for (let j = 0; j < c; j++) o.d[j] = A.d[i * c + j];
  return o;
}

export function concat(list) { // [1,c_k] を横に連結
  const C = list.reduce((s, t) => s + t.c, 0);
  const o = out(1, C, (g) => { let off = 0; for (const t of list) { const gt = t.grad(); for (let j = 0; j < t.c; j++) gt[j] += g[off + j]; off += t.c; } });
  let off = 0; for (const t of list) { o.d.set(t.d, off); off += t.c; }
  return o;
}

/** 行ごとの softmax */
export function softmaxRows(A) {
  const r = A.r, c = A.c;
  const o = out(r, c, (g) => {
    const gA = A.grad();
    for (let i = 0; i < r; i++) {
      let dot = 0; for (let j = 0; j < c; j++) dot += g[i * c + j] * o.d[i * c + j];
      for (let j = 0; j < c; j++) gA[i * c + j] += o.d[i * c + j] * (g[i * c + j] - dot);
    }
  });
  for (let i = 0; i < r; i++) {
    let m = -Infinity; for (let j = 0; j < c; j++) m = Math.max(m, A.d[i * c + j]);
    let s = 0; for (let j = 0; j < c; j++) { const e = Math.exp(A.d[i * c + j] - m); o.d[i * c + j] = e; s += e; }
    for (let j = 0; j < c; j++) o.d[i * c + j] /= s;
  }
  return o;
}

/** マスク付き log-softmax ([1,n]) 。mask[j]=1 の要素のみ有効、無効要素は -1e9 */
export function logSoftmaxMasked(u, maskIn) {
  const n = u.c;
  const mask = Uint8Array.from(maskIn); // 呼び出し側が後でマスクを書き換えるのでコピー
  const o = out(1, n, (g) => {
    const gu = u.grad();
    let gs = 0; for (let j = 0; j < n; j++) if (mask[j]) gs += g[j];
    for (let j = 0; j < n; j++) if (mask[j]) gu[j] += g[j] - Math.exp(o.d[j]) * gs;
  });
  let m = -Infinity; for (let j = 0; j < n; j++) if (mask[j]) m = Math.max(m, u.d[j]);
  let s = 0; for (let j = 0; j < n; j++) if (mask[j]) s += Math.exp(u.d[j] - m);
  const lse = m + Math.log(s);
  for (let j = 0; j < n; j++) o.d[j] = mask[j] ? u.d[j] - lse : -1e9;
  return o;
}

export function pick(A, j) { // スカラー [1,1]
  const o = out(1, 1, (g) => { A.grad()[j] += g[0]; });
  o.d[0] = A.d[j];
  return o;
}

export function sumScalars(list, coefs) { // Σ coef_k · s_k
  const o = out(1, 1, (g) => { for (let k = 0; k < list.length; k++) list[k].grad()[0] += g[0] * (coefs ? coefs[k] : 1); });
  let s = 0; for (let k = 0; k < list.length; k++) s += list[k].d[0] * (coefs ? coefs[k] : 1);
  o.d[0] = s;
  return o;
}

/* ===== パラメータ & 最適化 ===== */
export function param(r, c, rng, scaleInit, name) {
  const t = new T(r, c);
  const sd = scaleInit ?? Math.sqrt(2 / (r + c)); // Xavier
  for (let i = 0; i < t.d.length; i++) {
    const u = Math.max(rng(), 1e-12), v = rng();
    t.d[i] = sd * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  t.name = name; t.isParam = true;
  return t;
}

export class Adam {
  constructor(params, lr = 1e-3, b1 = 0.9, b2 = 0.999, eps = 1e-8) {
    this.params = params; this.lr = lr; this.b1 = b1; this.b2 = b2; this.eps = eps; this.t = 0;
    this.m = params.map((p) => new Float32Array(p.d.length));
    this.v = params.map((p) => new Float32Array(p.d.length));
  }
  zero() { for (const p of this.params) if (p.g) p.g.fill(0); }
  /** 勾配クリップ後に更新。各パラメータの勾配ノルムと更新量ノルムを返す (可視化用) */
  step(clip = 1.0) {
    let tot = 0;
    for (const p of this.params) if (p.g) for (const x of p.g) tot += x * x;
    tot = Math.sqrt(tot);
    const sc = tot > clip ? clip / tot : 1;
    this.t++;
    const { b1, b2, lr, eps } = this;
    const c1 = 1 - Math.pow(b1, this.t), c2 = 1 - Math.pow(b2, this.t);
    const stats = [];
    this.params.forEach((p, k) => {
      const g = p.g; if (!g) { stats.push({ name: p.name, gnorm: 0, unorm: 0 }); return; }
      const m = this.m[k], v = this.v[k];
      let gn = 0, un = 0;
      for (let i = 0; i < g.length; i++) {
        const gi = g[i] * sc; gn += gi * gi;
        m[i] = b1 * m[i] + (1 - b1) * gi;
        v[i] = b2 * v[i] + (1 - b2) * gi * gi;
        const u = lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + eps);
        p.d[i] -= u; un += u * u;
      }
      stats.push({ name: p.name, gnorm: Math.sqrt(gn), unorm: Math.sqrt(un) });
    });
    return { total: tot, stats };
  }
}
