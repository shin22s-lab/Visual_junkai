// 共通ユーティリティ: 乱数・インスタンス生成・距離・巡回長
export function mulberry32(seed) {
  let s = seed >>> 0;
  return function () {
    s = (s + 0x6D2B79F5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussian(rng) {
  const u = Math.max(rng(), 1e-12), v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** [0,1]^2 一様乱数で n 都市 */
export function randomInstance(n, seed = 1, kind = 'uniform') {
  const r = mulberry32(seed);
  const pts = [];
  if (kind === 'cluster') {
    const k = Math.max(2, Math.round(Math.sqrt(n) / 1.5));
    const centers = Array.from({ length: k }, () => [0.15 + 0.7 * r(), 0.15 + 0.7 * r()]);
    for (let i = 0; i < n; i++) {
      const c = centers[i % k];
      pts.push([clamp01(c[0] + 0.07 * gaussian(r)), clamp01(c[1] + 0.07 * gaussian(r))]);
    }
  } else if (kind === 'circle') {
    for (let i = 0; i < n; i++) {
      const a = 2 * Math.PI * r();
      const rad = 0.35 + 0.05 * (r() - 0.5);
      pts.push([0.5 + rad * Math.cos(a), 0.5 + rad * Math.sin(a)]);
    }
  } else {
    for (let i = 0; i < n; i++) pts.push([r(), r()]);
  }
  return pts;
}
const clamp01 = (x) => Math.min(1, Math.max(0, x));

/** 距離行列 (Float64Array, 行優先 n*n) */
export function distMatrix(pts) {
  const n = pts.length;
  const D = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      const d = Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]);
      D[i * n + j] = D[j * n + i] = d;
    }
  return D;
}

export function tourLength(tour, D, n) {
  let L = 0;
  for (let i = 0; i < tour.length; i++) L += D[tour[i] * n + tour[(i + 1) % tour.length]];
  return L;
}

export function isValidTour(tour, n) {
  if (tour.length !== n) return false;
  const seen = new Uint8Array(n);
  for (const v of tour) { if (v < 0 || v >= n || seen[v]) return false; seen[v] = 1; }
  return true;
}

export const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());
