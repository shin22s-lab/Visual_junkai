// ベンチマーク用 Web Worker: 1 インスタンスごとに結果を返す。停止は親側の terminate()。
import { AttentionModel } from './ml/attention.js?v=ae5ea75e1e';
import { makeSolvers, runInstance, assess, BENCH_METHODS } from './bench_core.js?v=ae5ea75e1e';

self.onmessage = (e) => {
  const { ns, kind, mode, N, nmax, batch, crit, model: mj } = e.data;
  const model = new AttentionModel(mj.cfg); model.load(mj);
  const solvers = makeSolvers(model);
  for (const n of ns) {
    const raw = Object.fromEntries(BENCH_METHODS.map((k) => [k, []]));
    const limit = mode === 'fixed' ? N : nmax;
    let i = 0, verdict = null;
    while (i < limit) {
      i++;
      const r = runInstance(n, i, kind, solvers);
      for (const k of BENCH_METHODS) raw[k].push(r.gaps[k]);
      self.postMessage({ type: 'inst', n, i, ...r });
      if (mode === 'auto' && i % batch === 0) { verdict = assess(raw, crit); if (verdict.sufficient) break; }
    }
    if (!verdict || verdict.N !== i) verdict = assess(raw, crit);
    self.postMessage({ type: 'ndone', n, N: i, sufficient: verdict.sufficient, hitMax: mode === 'auto' && !verdict.sufficient });
  }
  self.postMessage({ type: 'alldone' });
};
