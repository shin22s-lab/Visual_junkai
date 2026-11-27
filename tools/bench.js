// ベンチマーク (CLI 版): node tools/bench.js [N|auto] [n,n,...] [kind] [--json]
//   N    : 各 n で解く問題数 (固定)。auto なら「十分」になるまで (25 問ごとに判定、上限 2000)
//   出力 : 各手法の平均超過率 ± 95%CI 半幅, 最適解率, 最大, 判定。--json なら生データも JSON で
// 問題の seed はブラウザのベンチマークタブと同じなので、結果は一致する (時間を除く)。
import { AttentionModel } from '../js/ml/attention.js';
import pre from '../js/ml/pretrained_n20.js';
import { BENCH_METHODS, BENCH_NAMES, makeSolvers, runInstance, assess } from '../js/bench_core.js';
const [arg = '100', nsArg = '10,15,20,25,30', kind = 'uniform'] = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const asJSON = process.argv.includes('--json');
const auto = arg === 'auto', N = auto ? 2000 : +arg;
const model = new AttentionModel(pre.cfg); model.load(pre);
const solvers = makeSolvers(model);
const out = {};
for (const n of nsArg.split(',').map(Number)) {
  const raw = Object.fromEntries(BENCH_METHODS.map((k) => [k, []]));
  let a = null;
  for (let i = 1; i <= N; i++) {
    const r = runInstance(n, i, kind, solvers);
    for (const k of BENCH_METHODS) raw[k].push(r.gaps[k]);
    if (auto && i % 25 === 0 && (a = assess(raw)).sufficient) break;
  }
  a = assess(raw);
  out[n] = { N: a.N, sufficient: a.sufficient, raw };
  if (!asJSON) {
    console.log(`n=${n}  N=${a.N}  判定: ${a.sufficient ? '十分' : '不十分'}`);
    for (const k of BENCH_METHODS) { const s = a.S[k], p = a.precision.find((x) => x.k === k); console.log(`  ${BENCH_NAMES[k].padEnd(12)} ${s.mean.toFixed(2).padStart(6)}% ± ${s.hw.toFixed(2)}  最適 ${(100 * s.optRate).toFixed(0).padStart(3)}%  最大 ${s.max.toFixed(1)}%${p.ok ? '' : '  ← 精度未達'}`); }
    console.log('  順位: ' + BENCH_NAMES[a.order[0]] + a.pairs.map((p) => ` ${p.verdict === 'diff' ? '<' : p.verdict === 'equiv' ? '≈' : '?'} ${BENCH_NAMES[p.b]}`).join(''));
  }
}
if (asJSON) console.log(JSON.stringify(out));
