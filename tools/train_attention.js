// 事前学習スクリプト: node tools/train_attention.js [steps]
// 出力: js/ml/pretrained_n20.js (重み + 学習履歴の要約)
import fs from 'fs';
import { AttentionModel, Trainer } from '../js/ml/attention.js';
import { randomInstance, distMatrix, tourLength } from '../js/core.js';
import * as A from '../js/algos.js';
const STEPS = +(process.argv[2] || 3000), N = 20;
const model = new AttentionModel({ d: 32, ff: 64, layers: 2, seed: 1 });
const tr = new Trainer(model, { n: N, batch: 16, samples: 8, lr: 1e-3, seed: 2026 });
const val = Array.from({ length: 30 }, (_, s) => randomInstance(N, 5000 + s));
const ref = val.map((P) => { const D = distMatrix(P); return tourLength(A.localSearch(D, N, A.bestNearestNeighbor(D, N)), D, N); });
const evalGap = () => val.reduce((acc, P, k) => acc + tourLength(model.solve(P), distMatrix(P), N) / ref[k] - 1, 0) / val.length;
let best = Infinity, bestJSON = null; const hist = [];
const t0 = Date.now();
for (let s = 1; s <= STEPS; s++) {
  tr.opt.lr = 1e-3 * Math.max(0.15, 1 - s / STEPS);
  const r = tr.trainStep();
  if (s % 50 === 0) {
    const gap = evalGap();
    hist.push({ step: s, meanLen: +r.meanLen.toFixed(4), gap: +gap.toFixed(4), entropy: +tr.history.entropy.at(-1).toFixed(4) });
    if (gap < best) { best = gap; bestJSON = model.toJSON(); }
    console.log(s, r.meanLen.toFixed(3), 'gap', (100 * gap).toFixed(2) + '%', ((Date.now() - t0) / 1000).toFixed(0) + 's');
  }
}
const out = { n: N, steps: STEPS, valGapVsLS: +best.toFixed(4), note: 'gap は 30 個の検証インスタンス (n=20) で 最近傍法→2-opt/Or-opt の解に対する平均超過率 (greedy デコード)', history: hist, ...bestJSON };
fs.writeFileSync(new URL('../js/ml/pretrained_n20.js', import.meta.url), '// 自動生成: tools/train_attention.js\nexport default ' + JSON.stringify(out) + ';\n');
console.log('saved best gap', best);
