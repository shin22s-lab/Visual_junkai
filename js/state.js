// アプリ全体で共有する状態 (現在のインスタンス, Attention モデル)
import { randomInstance, distMatrix } from './core.js?v=e869abac31';

export const S = { n: 30, seed: 1, kind: 'uniform', pts: null, D: null, model: null, modelTag: '' };
const listeners = [];
export function onInstance(f) { listeners.push(f); }
export function setInstance(n, seed, kind) {
  S.n = Math.max(5, Math.min(200, n | 0)); S.seed = seed | 0; S.kind = kind;
  S.pts = randomInstance(S.n, S.seed, S.kind);
  S.D = distMatrix(S.pts);
  listeners.forEach((f) => f());
}

/** 主成分分析 (上位 2 成分): X は n×d (Float32Array 行優先) */
export function pca2(X, n, d) {
  const mu = new Float64Array(d);
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) mu[j] += X[i * d + j] / n;
  const C = new Float64Array(d * d);
  for (let i = 0; i < n; i++) for (let a = 0; a < d; a++) { const xa = X[i * d + a] - mu[a]; for (let b = 0; b < d; b++) C[a * d + b] += xa * (X[i * d + b] - mu[b]) / n; }
  const comps = [], vars = [];
  for (let c = 0; c < 2; c++) {
    let v = new Float64Array(d).map((_, k) => Math.sin(k + 1 + c));
    let lam = 0;
    for (let it = 0; it < 100; it++) {
      const w = new Float64Array(d);
      for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) w[a] += C[a * d + b] * v[b];
      for (const u of comps) { let dt = 0; for (let k = 0; k < d; k++) dt += w[k] * u[k]; for (let k = 0; k < d; k++) w[k] -= dt * u[k]; }
      lam = Math.hypot(...w) || 1e-12; v = w.map((x) => x / lam);
    }
    comps.push(v); vars.push(lam);
  }
  let tot = 0; for (let a = 0; a < d; a++) tot += C[a * d + a];
  const proj = comps.map((u) => Array.from({ length: n }, (_, i) => { let s = 0; for (let k = 0; k < d; k++) s += (X[i * d + k] - mu[k]) * u[k]; return s; }));
  return { x: proj[0], y: proj[1], explained: vars.map((v) => v / (tot || 1)) };
}

/** タブが表示中か */
export const visible = (id) => document.getElementById('tab-' + id).classList.contains('active');
