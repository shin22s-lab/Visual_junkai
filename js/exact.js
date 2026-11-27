// 厳密解法: 分枝限定法 (Branch and Bound) + Held-Karp 1-tree 下界 (Volgenant-Jonker 型)
//  下界: 頂点ポテンシャル π を劣勾配法で調整した 1-tree の重み
//        L(π) = min_{1-tree T} Σ_{(i,j)∈T} (c_ij + π_i + π_j) − 2 Σ π_i  ≤  最適巡回長
//  分枝: 次数 > 2 の頂点 v の木の辺 e1, e2 について
//        (a) e1 禁止 / (b) e1 強制・e2 禁止 / (c) e1, e2 強制
//  全頂点の次数が 2 の 1-tree は巡回路そのもの → 上界更新。下界 ≥ 上界 の部分木は枝刈り。
// n に上限はないが、計算時間はインスタンス次第で急増しうる (NP 困難)。

const EPS = 1e-9;

export function branchAndBound(D, n, { initTour, onProgress = null, shouldStop = () => false, progressMs = 250 } = {}) {
  const t0 = Date.now();
  if (n <= 3) { const t = Array.from({ length: n }, (_, i) => i); return { tour: t, len: len(t), optimal: true, lb: len(t), nodes: 1, ms: 0 }; }
  function len(t) { let s = 0; for (let i = 0; i < t.length; i++) s += D[t[i] * n + t[(i + 1) % t.length]]; return s; }

  let bestTour = initTour.slice(), UB = len(bestTour);
  const state = new Int8Array(n * n);   // 0 自由, 1 強制, -1 禁止
  const fc = new Int32Array(n);         // 頂点ごとの強制辺数
  let nForced = 0;
  const setE = (i, j, s) => { state[i * n + j] = state[j * n + i] = s; };

  // 作業領域
  const key = new Float64Array(n), par = new Int32Array(n), inT = new Uint8Array(n), deg = new Int32Array(n);
  const tA = new Int32Array(n), tB = new Int32Array(n); // 1-tree の辺 (n 本)

  /** π の下での 1-tree。不能なら Infinity */
  function oneTree(pi) {
    const allowed = (i, j) => { const s = state[i * n + j]; return s === 1 || (s === 0 && fc[i] < 2 && fc[j] < 2); };
    const w = (i, j) => D[i * n + j] + pi[i] + pi[j] - (state[i * n + j] === 1 ? 1e7 : 0);
    // Prim (頂点 1..n-1)
    key.fill(Infinity); inT.fill(0); par.fill(-1);
    key[1] = 0;
    let ne = 0;
    for (let it = 1; it < n; it++) {
      let u = -1, bk = Infinity;
      for (let v = 1; v < n; v++) if (!inT[v] && key[v] < bk) { bk = key[v]; u = v; }
      if (u < 0) return Infinity;
      inT[u] = 1;
      if (par[u] >= 0) { tA[ne] = par[u]; tB[ne] = u; ne++; }
      for (let v = 1; v < n; v++) if (!inT[v] && v !== u && allowed(u, v)) { const x = w(u, v); if (x < key[v]) { key[v] = x; par[v] = u; } }
    }
    // 頂点 0 から 2 本
    let a = -1, b = -1, wa = Infinity, wb = Infinity;
    for (let v = 1; v < n; v++) {
      if (!allowed(0, v)) continue;
      const x = w(0, v);
      if (x < wa) { b = a; wb = wa; a = v; wa = x; } else if (x < wb) { b = v; wb = x; }
    }
    if (b < 0) return Infinity;
    tA[ne] = 0; tB[ne] = a; ne++; tA[ne] = 0; tB[ne] = b; ne++;
    deg.fill(0);
    let L = 0, sp = 0;
    for (let k = 0; k < ne; k++) {
      const i = tA[k], j = tB[k];
      deg[i]++; deg[j]++;
      L += D[i * n + j] + pi[i] + pi[j];
    }
    for (let v = 0; v < n; v++) sp += pi[v];
    // 強制辺が木に入っていなければ不能 (サブツアー等)
    for (let v = 0; v < n; v++) if (fc[v] > deg[v]) return Infinity;
    return L - 2 * sp;
  }

  /** 劣勾配法で π を改善。最良の下界と π を返す */
  function ascent(pi, iters, lam0) {
    let best = oneTree(pi), bestPi = pi.slice(), lam = lam0, sinceImp = 0;
    if (best === Infinity) return { lb: Infinity, pi };
    let cur = best;
    for (let it = 0; it < iters; it++) {
      let g2 = 0, tour = true;
      for (let v = 0; v < n; v++) { const g = deg[v] - 2; g2 += g * g; if (g) tour = false; }
      if (tour || cur >= UB - EPS) break;
      const t = (lam * (UB - cur)) / g2;
      for (let v = 0; v < n; v++) pi[v] += t * (deg[v] - 2);
      cur = oneTree(pi);
      if (cur === Infinity) break;
      if (cur > best + 1e-12) { best = cur; bestPi = pi.slice(); sinceImp = 0; } else if (++sinceImp >= Math.max(5, n >> 2)) { lam *= 0.5; sinceImp = 0; }
      if (lam < 1e-6) break;
    }
    oneTree(bestPi); // deg / tA / tB を最良 π のものに戻す
    return { lb: best, pi: bestPi };
  }

  // 強制辺で閉路ができるか (全巡回の完成は除く)
  function makesCycle(a, b) {
    if (nForced === n - 1) return false;
    let prev = -1, cur = a;
    for (let guard = 0; guard < n; guard++) {
      let nxt = -1;
      for (let v = 0; v < n; v++) if (v !== prev && v !== cur && state[cur * n + v] === 1) { nxt = v; break; }
      if (nxt < 0) return false;
      if (nxt === b) return true;
      prev = cur; cur = nxt;
    }
    return false;
  }
  function force(i, j, undo) {
    if (state[i * n + j] !== 0 || fc[i] >= 2 || fc[j] >= 2 || makesCycle(i, j)) return false;
    setE(i, j, 1); fc[i]++; fc[j]++; nForced++; undo.push([i, j, 1]); return true;
  }
  function forbid(i, j, undo) {
    if (state[i * n + j] !== 0) return state[i * n + j] === -1;
    setE(i, j, -1); undo.push([i, j, -1]); return true;
  }
  function revert(undo) {
    for (let k = undo.length - 1; k >= 0; k--) { const [i, j, s] = undo[k]; setE(i, j, 0); if (s === 1) { fc[i]--; fc[j]--; nForced--; } }
  }

  // 根
  const root = ascent(new Float64Array(n), Math.min(4000, 40 * n), 2.0);
  const rootLB = root.lb;
  let nodes = 0, lastP = Date.now(), stopped = false;
  const report = (force = false) => {
    if (!onProgress) return;
    const now = Date.now();
    if (!force && now - lastP < progressMs) return;
    lastP = now;
    onProgress({ ub: UB, lb: rootLB, nodes, ms: now - t0, tour: bestTour });
  };
  report(true);

  function tourFromTree() {
    const adj = Array.from({ length: n }, () => []);
    for (let k = 0; k < n; k++) { adj[tA[k]].push(tB[k]); adj[tB[k]].push(tA[k]); }
    const t = [0]; let prev = -1, cur = 0;
    for (let s = 1; s < n; s++) { const nx = adj[cur][0] !== prev ? adj[cur][0] : adj[cur][1]; t.push(nx); prev = cur; cur = nx; }
    return t;
  }

  function explore(pi, depth) {
    if (stopped) return;
    if (shouldStop()) { stopped = true; return; }
    nodes++;
    report();
    const r = ascent(pi, depth === 0 ? 0 : Math.max(10, n >> 1), 0.5);
    if (r.lb >= UB - EPS) return;
    // 1-tree が巡回路か
    let v = -1, maxd = 2;
    for (let u = 0; u < n; u++) if (deg[u] > maxd) { maxd = deg[u]; v = u; }
    if (v < 0) {
      const t = tourFromTree(), L = len(t);
      if (L < UB - EPS) { UB = L; bestTour = t; report(true); }
      return;
    }
    // v に接続する自由な木の辺を (コストの安い順に) 2 本
    const inc = [];
    for (let k = 0; k < n; k++) { const i = tA[k], j = tB[k]; if (i === v || j === v) { const o = i === v ? j : i; if (state[v * n + o] === 0) inc.push(o); } }
    inc.sort((x, y) => D[v * n + x] - D[v * n + y]);
    const e1 = inc[inc.length - 1], e2 = inc[inc.length - 2]; // 高い辺から禁止を試す
    const kids = [];
    kids.push((u) => forbid(v, e1, u));
    if (e2 !== undefined) kids.push((u) => force(v, e1, u) && forbid(v, e2, u));
    if (e2 !== undefined && fc[v] === 0) kids.push((u) => force(v, e1, u) && force(v, e2, u));
    else if (e2 === undefined) kids.push((u) => force(v, e1, u));
    const basePi = r.pi;
    for (const mk of kids) {
      const undo = [];
      if (mk(undo)) explore(basePi.slice(), depth + 1);
      revert(undo);
      if (stopped) return;
    }
  }
  explore(root.pi, 0);
  report(true);
  return { tour: bestTour, len: UB, optimal: !stopped, lb: stopped ? rootLB : UB, rootLB, nodes, ms: Date.now() - t0 };
}
