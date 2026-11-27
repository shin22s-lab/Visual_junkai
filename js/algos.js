// 古典アルゴリズム: 最近傍法 / 2-opt+Or-opt 局所探索 / 焼きなまし法 / (参照用) Held-Karp 厳密DP
// rec (配列) を渡すとアニメーション用のスナップショットを記録する。ベンチ時は null。
import { mulberry32, tourLength, now } from './core.js?v=e869abac31';

/* ---------- 1. 最近傍法 (Nearest Neighbor) : O(n^2), 実装が最も容易 ---------- */
export function nearestNeighbor(D, n, start = 0, rec = null) {
  const visited = new Uint8Array(n);
  const tour = [start];
  visited[start] = 1;
  let cur = start;
  for (let s = 1; s < n; s++) {
    let best = -1, bd = Infinity;
    for (let j = 0; j < n; j++) if (!visited[j] && D[cur * n + j] < bd) { bd = D[cur * n + j]; best = j; }
    if (rec) rec.push({ tour: tour.slice(), from: cur, to: best, note: `都市${cur} から未訪問で最も近い 都市${best} (距離 ${bd.toFixed(3)})` });
    tour.push(best); visited[best] = 1; cur = best;
  }
  if (rec) rec.push({ tour: tour.slice(), closed: true, note: '全都市訪問 → 出発点へ戻る' });
  return tour;
}

/** 全出発点で NN を試し最良を返す (Multi-start NN) */
export function bestNearestNeighbor(D, n) {
  let best = null, bl = Infinity;
  for (let s = 0; s < n; s++) {
    const t = nearestNeighbor(D, n, s);
    const L = tourLength(t, D, n);
    if (L < bl) { bl = L; best = t; }
  }
  return best;
}

/* ---------- 2. 2-opt + Or-opt 局所探索 ---------- */
function reverseSeg(t, i, j) { while (i < j) { const x = t[i]; t[i] = t[j]; t[j] = x; i++; j--; } }

/** 2-opt を1パス (first improvement)。改善があれば true */
function twoOptPass(t, D, n, rec, lenRef) {
  let improved = false;
  for (let i = 0; i < n - 1; i++) {
    const a = t[i], b = t[i + 1];
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue;
      const c = t[j], d = t[(j + 1) % n];
      const delta = D[a * n + c] + D[b * n + d] - D[a * n + b] - D[c * n + d];
      if (delta < -1e-12) {
        reverseSeg(t, i + 1, j);
        lenRef.v += delta;
        if (rec) rec.push({ tour: t.slice(), removed: [[a, b], [c, d]], added: [[a, c], [b, d]], len: lenRef.v, note: `2-opt: 辺(${a},${b}),(${c},${d}) を (${a},${c}),(${b},${d}) に張替え Δ=${delta.toFixed(4)}` });
        improved = true;
        return true; // 張替え後は i を進めず再走査 (単純さ優先)
      }
    }
  }
  return improved;
}

/** Or-opt: 長さ 1..3 の区間を別の位置へ (向き反転も含め) 挿入 */
function orOptPass(t, D, n, rec, lenRef) {
  for (let L = 1; L <= 3; L++) {
    if (n < L + 3) continue;
    for (let i = 0; i < n; i++) {
      const seg = [];
      for (let k = 0; k < L; k++) seg.push(t[(i + k) % n]);
      const prev = t[(i - 1 + n) % n], next = t[(i + L) % n];
      const s0 = seg[0], sL = seg[L - 1];
      const removeGain = D[prev * n + s0] + D[sL * n + next] - D[prev * n + next];
      // 残りの巡回 (next から始めて prev まで)
      const rest = [];
      for (let k = 0; k < n - L; k++) rest.push(t[(i + L + k) % n]);
      for (let k = 0; k < rest.length - 1; k++) {
        const p = rest[k], q = rest[k + 1];
        const ins1 = D[p * n + s0] + D[sL * n + q] - D[p * n + q];
        const ins2 = D[p * n + sL] + D[s0 * n + q] - D[p * n + q];
        const ins = Math.min(ins1, ins2);
        if (ins - removeGain < -1e-12) {
          const s = ins2 < ins1 ? seg.slice().reverse() : seg;
          const nt = rest.slice(0, k + 1).concat(s, rest.slice(k + 1));
          for (let z = 0; z < n; z++) t[z] = nt[z];
          lenRef.v += ins - removeGain;
          if (rec) rec.push({ tour: t.slice(), moved: s.slice(), len: lenRef.v, note: `Or-opt: 区間[${seg.join(',')}] を ${p}–${q} の間へ移動 Δ=${(ins - removeGain).toFixed(4)}` });
          return true;
        }
      }
    }
  }
  return false;
}

export function localSearch(D, n, init, rec = null, maxIter = 1e6) {
  const t = init.slice();
  const lenRef = { v: tourLength(t, D, n) };
  if (rec) rec.push({ tour: t.slice(), len: lenRef.v, note: '初期解 (最近傍法)' });
  let it = 0;
  while (it++ < maxIter) {
    if (twoOptPass(t, D, n, rec, lenRef)) continue;
    if (orOptPass(t, D, n, rec, lenRef)) continue;
    break;
  }
  if (rec) rec.push({ tour: t.slice(), len: lenRef.v, note: '2-opt / Or-opt いずれも改善なし → 局所最適' });
  return t;
}

/* ---------- 3. 焼きなまし法 (Simulated Annealing) ----------
 * 近傍: 2-opt 反転 (確率 1/2) と 1 都市挿入 (確率 1/2)
 * 受理: Metropolis 規準 exp(-Δ/T)、温度は幾何冷却 T_{k+1} = α T_k
 */
export function simulatedAnnealing(D, n, init, opts = {}, rec = null) {
  const rng = mulberry32(opts.seed ?? 7);
  const iters = opts.iters ?? Math.min(600000, 5000 * n);
  let cur = init.slice();
  let len = tourLength(cur, D, n);
  const T0 = opts.T0 ?? 0.4 * len / n;      // 平均辺長の 0.4 倍
  const Tend = opts.Tend ?? T0 * 2e-3;
  const alpha = Math.pow(Tend / T0, 1 / iters);
  let T = T0;
  let best = cur.slice(), bestLen = len;
  const every = Math.max(1, Math.floor(iters / 500));
  let acc = 0, tried = 0;
  for (let it = 0; it < iters && n > 4; it++) {
    if (rng() < 0.5) { // 2-opt
      let i = Math.floor(rng() * n), j = Math.floor(rng() * n);
      if (i > j) { const z = i; i = j; j = z; }
      if (j - i >= 2 && !(i === 0 && j === n - 1)) {
        const a = cur[i], b = cur[i + 1], c = cur[j], d = cur[(j + 1) % n];
        const dl = D[a * n + c] + D[b * n + d] - D[a * n + b] - D[c * n + d];
        tried++;
        if (dl < 0 || rng() < Math.exp(-dl / T)) { reverseSeg(cur, i + 1, j); len += dl; acc++; }
      }
    } else { // 1 都市を別の辺へ挿入
      const i = Math.floor(rng() * n), j = Math.floor(rng() * n);
      if (j !== i && j !== (i - 1 + n) % n) {
        const x = cur[i], p = cur[(i - 1 + n) % n], q = cur[(i + 1) % n];
        const c = cur[j], d = cur[(j + 1) % n];
        const dl = D[p * n + q] - D[p * n + x] - D[x * n + q] + D[c * n + x] + D[x * n + d] - D[c * n + d];
        tried++;
        if (dl < 0 || rng() < Math.exp(-dl / T)) {
          cur.splice(i, 1);
          const jj = cur.indexOf(c);
          cur.splice(jj + 1, 0, x);
          len += dl; acc++;
        }
      }
    }
    if (len < bestLen - 1e-12) { bestLen = len; best = cur.slice(); }
    T *= alpha;
    if (rec && it % every === 0) {
      rec.push({ tour: cur.slice(), best: best.slice(), len, bestLen, T, accRate: tried ? acc / tried : 0, it, note: `iter ${it}  T=${T.toExponential(2)}  受理率=${tried ? (100 * acc / tried).toFixed(1) : 0}%` });
      acc = 0; tried = 0;
    }
  }
  // 仕上げに局所探索
  const fin = localSearch(D, n, best);
  const fl = tourLength(fin, D, n);
  if (rec) rec.push({ tour: fin.slice(), best: fin.slice(), len: fl, bestLen: fl, T, accRate: 0, it: iters, note: '終了 → 最良解に 2-opt/Or-opt で仕上げ' });
  return fin;
}

/* ---------- 参照: Held-Karp 厳密解 (n ≤ 20) ----------
 * 計算量 O(n² 2ⁿ), メモリ O(n 2ⁿ)。n=20 で dp 約 40MB (Float32) + 親表 10MB、数秒かかる */
export const HK_MAX = 20;      // 厳密解を計算する上限
export const HK_HEAVY = 15;    // これ以上は高負荷 (数百 ms〜数秒、数十 MB)
export function heldKarp(D, n) {
  if (n > HK_MAX) return null;
  if (n <= 3) return Array.from({ length: n }, (_, i) => i);
  const m = n - 1, full = 1 << m;
  const dp = new Float32Array(full * m).fill(Infinity); // n=20 でのメモリ節約 (長さは最後に倍精度で再計算)
  const par = new Int8Array(full * m).fill(-1);
  for (let j = 0; j < m; j++) dp[(1 << j) * m + j] = D[0 * n + (j + 1)];
  for (let S = 1; S < full; S++) {
    for (let j = 0; j < m; j++) {
      if (!(S & (1 << j))) continue;
      const v = dp[S * m + j];
      if (v === Infinity) continue;
      for (let k = 0; k < m; k++) {
        if (S & (1 << k)) continue;
        const S2 = S | (1 << k), nv = v + D[(j + 1) * n + (k + 1)];
        if (nv < dp[S2 * m + k]) { dp[S2 * m + k] = nv; par[S2 * m + k] = j; }
      }
    }
  }
  let best = Infinity, last = -1;
  for (let j = 0; j < m; j++) { const v = dp[(full - 1) * m + j] + D[(j + 1) * n]; if (v < best) { best = v; last = j; } }
  const tour = [];
  let S = full - 1, j = last;
  while (j !== -1) { tour.push(j + 1); const pj = par[S * m + j]; S &= ~(1 << j); j = pj; }
  tour.push(0);
  return tour.reverse();
}

/** 計測ラッパ */
export function timeit(fn, minMs = 30) {
  let out, reps = 0;
  const t0 = now();
  do { out = fn(); reps++; } while (now() - t0 < minMs && reps < 1000);
  return { out, ms: (now() - t0) / reps };
}
