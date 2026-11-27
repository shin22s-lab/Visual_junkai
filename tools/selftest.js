// 簡易セルフテスト: node tools/selftest.js
import { randomInstance, distMatrix, tourLength, isValidTour } from '../js/core.js';
import * as A from '../js/algos.js';
import { SOM } from '../js/ml/som.js';
import { QLearner } from '../js/ml/qlearn.js';
import { AttentionModel } from '../js/ml/attention.js';
import pre from '../js/ml/pretrained_n20.js';
import { branchAndBound } from '../js/exact.js';
const m = new AttentionModel(pre.cfg); m.load(pre);
let ok = true;
for (const n of [8, 12, 16, 20, 30, 60]) {
  const P = randomInstance(n, 11), D = distMatrix(P);
  const nn = A.nearestNeighbor(D, n, 0);
  const res = { nn, ls: A.localSearch(D, n, nn), sa: A.simulatedAnnealing(D, n, nn), som: new SOM(P).run(), q: new QLearner(P).run(), attn: m.solve(P), opt: A.heldKarp(D, n) };
  if (n <= 60) res.bnb = branchAndBound(D, n, { initTour: res.ls }).tour;
  if (res.opt && Math.abs(tourLength(res.bnb, D, n) - tourLength(res.opt, D, n)) > 1e-6) { ok = false; console.log('B&B != Held-Karp', n); }
  const line = Object.entries(res).map(([k, t]) => { if (!t) return `${k}=-`; if (!isValidTour(t, n)) { ok = false; return `${k}=INVALID`; } return `${k}=${tourLength(t, D, n).toFixed(3)}`; });
  if (res.opt) for (const [k, t] of Object.entries(res)) if (tourLength(t, D, n) < tourLength(res.opt, D, n) - 1e-9) { ok = false; console.log('shorter than optimum?!', k); }
  console.log(`n=${n}`, line.join('  '));
}
console.log(ok ? 'OK' : 'FAILED'); process.exit(ok ? 0 : 1);
