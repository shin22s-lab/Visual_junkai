import { S } from '../state.js?v=ae5ea75e1e';
import { BENCH_METHODS, BENCH_NAMES, assess, summarize } from '../bench_core.js?v=ae5ea75e1e';
import { prep, label, lineChart, COLORS } from '../draw.js?v=ae5ea75e1e';

const $ = (id) => document.getElementById(id);
let worker = null, data = {}, ns = [], running = false, dirty = false, t0 = 0, crit = null;

function readCrit() {
  return { epsAbs: +$('b-eabs').value, epsRel: +$('b-erel').value / 100, delta: +$('b-delta').value, minN: 30 };
}

function start() {
  stop();
  ns = $('b-ns').value.split(/[,\s]+/).map(Number).filter((x) => x >= 5 && x <= 200);
  if (!ns.length) return;
  const mode = $('b-mode').value;
  crit = readCrit();
  data = Object.fromEntries(ns.map((n) => [n, { raw: Object.fromEntries(BENCH_METHODS.map((k) => [k, []])), ms: Object.fromEntries(BENCH_METHODS.map((k) => [k, 0])), optMs: 0, N: 0, done: false, hitMax: false, hist: [] }]));
  worker = new Worker(new URL('../bench_worker.js?v=ae5ea75e1e', import.meta.url), { type: 'module' });
  worker.onmessage = onMsg;
  worker.onerror = (e) => { $('b-status').textContent = 'エラー: ' + (e.message || e); console.error(e); };
  worker.postMessage({ ns, kind: $('b-kind').value, mode, N: Math.max(30, +$('b-N').value | 0), nmax: Math.max(30, +$('b-nmax').value | 0), batch: 25, crit, model: S.model.toJSON() });
  running = true; t0 = performance.now();
  $('b-run').textContent = '⏹ 停止';
  loop();
}
function stop() { if (worker) { worker.terminate(); worker = null; } running = false; $('b-run').textContent = '▶ ベンチマーク実行'; }

function onMsg(e) {
  const m = e.data;
  if (m.type === 'inst') {
    const d = data[m.n];
    for (const k of BENCH_METHODS) { d.raw[k].push(m.gaps[k]); d.ms[k] += m.ms[k]; }
    d.optMs += m.optMs; d.N = m.i;
    if (d.N >= 10 && (d.N % 5 === 0 || d.N <= 30)) { const a = assess(d.raw, crit); d.hist.push({ N: d.N, hw: Object.fromEntries(BENCH_METHODS.map((k) => [k, a.S[k].hw])) }); }
    dirty = true;
  } else if (m.type === 'ndone') { Object.assign(data[m.n], { done: true, sufficient: m.sufficient, hitMax: m.hitMax }); dirty = true; }
  else if (m.type === 'alldone') { stop(); dirty = true; }
}

function loop() { if (dirty) { render(); dirty = false; } if (running || dirty) requestAnimationFrame(loop); }

/* ---------- 描画 ---------- */
function errChart() {
  const cv = $('b-chart'), { ctx, w, h } = prep(cv);
  const L = 48, R = 12, T = 40, B = 32;
  const xs = ns.filter((n) => data[n]?.N > 1);
  if (!xs.length) { label(ctx, '実行するとここに 平均超過率 ± 95%信頼区間 が出ます', 16, h / 2, { color: COLORS.dim }); return; }
  let hi = 0;
  for (const n of xs) for (const k of BENCH_METHODS) { const s = summarize(data[n].raw[k]); hi = Math.max(hi, s.mean + s.hw); }
  hi = hi * 1.08 || 1;
  const x0 = Math.min(...ns), x1 = Math.max(...ns);
  const X = (n) => (x1 === x0 ? (L + w - R) / 2 : L + ((n - x0) / (x1 - x0)) * (w - L - R));
  const Y = (v) => T + (1 - v / hi) * (h - T - B);
  ctx.strokeStyle = COLORS.grid; ctx.fillStyle = COLORS.dim; ctx.font = '10px system-ui'; ctx.textAlign = 'right';
  for (let i = 0; i <= 5; i++) { const v = (hi * i) / 5, y = Y(v); ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(w - R, y); ctx.stroke(); ctx.fillText(v.toFixed(v < 2 ? 2 : 1) + '%', L - 4, y + 3); }
  ctx.textAlign = 'center'; for (const n of ns) ctx.fillText('n=' + n, X(n), h - B + 14);
  label(ctx, '最適解に対する平均超過率 [%] と 95% 信頼区間 (縦棒)', L, 16, { size: 12 });
  BENCH_METHODS.forEach((k, j) => {
    const off = (j - 2.5) * 3; // 縦棒が重ならないよう少しずらす
    const pts = xs.map((n) => ({ n, s: summarize(data[n].raw[k]) }));
    ctx.save(); ctx.strokeStyle = COLORS[k]; ctx.fillStyle = COLORS[k]; ctx.lineWidth = 1.8;
    ctx.beginPath(); pts.forEach((p, i) => { const x = X(p.n) + off, y = Y(p.s.mean); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke();
    for (const p of pts) {
      const x = X(p.n) + off;
      ctx.beginPath(); ctx.moveTo(x, Y(Math.max(0, p.s.mean - p.s.hw))); ctx.lineTo(x, Y(p.s.mean + p.s.hw)); ctx.stroke();
      ctx.beginPath(); ctx.arc(x, Y(p.s.mean), 3, 0, 2 * Math.PI); ctx.fill();
    }
    ctx.restore();
  });
  let lx = w - R; ctx.font = '11px system-ui';
  for (const k of [...BENCH_METHODS].reverse()) { const t = BENCH_NAMES[k], tw = ctx.measureText(t).width; lx -= tw + 18; ctx.fillStyle = COLORS[k]; ctx.fillRect(lx, 26, 10, 3); ctx.fillStyle = COLORS.text; ctx.textAlign = 'left'; ctx.fillText(t, lx + 13, 31); }
}

function convChart() {
  const n = +$('b-conv-n').value || ns[ns.length - 1];
  const d = data[n];
  if (!d) { prep($('b-conv')); return; }
  const tolLine = crit ? crit.epsAbs : 0.25;
  lineChart($('b-conv'), BENCH_METHODS.map((k) => ({ name: BENCH_NAMES[k], data: d.hist.map((h) => (h.hw[k] > 1e-3 ? h.hw[k] : NaN)), xs: d.hist.map((h) => h.N), color: COLORS[k] })), { title: `n=${n}: 95%信頼区間の半幅 [pt] vs 問題数 N (対数軸, 破線 = 絶対許容 ${tolLine}pt, 0 の点は省略)`, logY: true, hline: tolLine, xlabel: 'N (問題数)' });
}

function table() {
  const rows = [];
  for (const n of ns) {
    const d = data[n]; if (!d || !d.N) continue;
    const a = assess(d.raw, crit);
    const st = d.done ? (a.sufficient ? `<span class="ok">✓ 十分 (N=${d.N})</span>` : d.hitMax ? `<span class="warn">上限 N=${d.N} で未達</span>` : `N=${d.N} (固定)`) : `計算中… N=${d.N}`;
    const verdict = a.N >= 30 ? (a.sufficient ? '<span class="ok">十分</span>' : '<span class="warn">不十分</span>') : '—';
    const cells = BENCH_METHODS.map((k) => {
      const s = a.S[k], p = a.precision.find((x) => x.k === k);
      return `<td class="${p && !p.ok ? 'bad' : ''}">${s.mean.toFixed(2)} <span class="pm">± ${s.hw.toFixed(2)}</span><br><span class="small">最適 ${(100 * s.optRate).toFixed(0)}% · 最大 ${s.max.toFixed(1)} · ${(d.ms[k] / d.N).toFixed(1)}ms</span></td>`;
    }).join('');
    const pairs = a.order.length ? BENCH_NAMES[a.order[0]] + a.pairs.map((p) => ` ${p.verdict === 'diff' ? '<b class="ok">&lt;</b>' : p.verdict === 'equiv' ? '<b class="eq">≈</b>' : '<b class="warn">?</b>'} ${BENCH_NAMES[p.b]}`).join('') : '';
    rows.push(`<tr><td>n=${n}<br><span class="small">${st}<br>判定: ${verdict}<br>厳密解 ${(d.optMs / d.N).toFixed(1)}ms</span></td>${cells}</tr><tr class="pairs"><td></td><td colspan="${BENCH_METHODS.length}">順位: ${pairs}</td></tr>`);
  }
  $('b-table').innerHTML = `<tr><th>n</th>${BENCH_METHODS.map((k) => `<th><span class="sw" style="background:${COLORS[k]}"></span>${BENCH_NAMES[k]}</th>`).join('')}</tr>` + rows.join('');
}

function render() {
  errChart(); convChart(); table();
  const tot = ns.reduce((s, n) => s + (data[n]?.N || 0), 0);
  $('b-status').textContent = `${running ? '実行中' : '完了/停止'} · 合計 ${tot.toLocaleString()} 問 · ${((performance.now() - t0) / 1000).toFixed(1)} s`;
  const sel = $('b-conv-n');
  if (sel.options.length !== ns.length) { sel.innerHTML = ns.map((n) => `<option>${n}</option>`).join(''); sel.value = String(ns[ns.length - 1]); }
}

export function init() {
  $('b-run').onclick = () => (running ? stop() : start());
  $('b-mode').onchange = () => { const a = $('b-mode').value === 'auto'; $('b-N-wrap').hidden = a; $('b-auto-wrap').hidden = !a; };
  $('b-conv-n').onchange = convChart;
  for (const id of ['b-eabs', 'b-erel', 'b-delta']) $(id).onchange = () => { if (!running && Object.keys(data).length) { crit = readCrit(); render(); } };
}
export function onShow() { if (Object.keys(data).length) render(); else { errChart(); prep($('b-conv')); } }
