import { S, setInstance } from './state.js?v=e869abac31';
import { AttentionModel } from './ml/attention.js?v=e869abac31';
import pretrained from './ml/pretrained_n20.js?v=e869abac31';
import * as compare from './tabs/compare.js?v=e869abac31';
import * as algo from './tabs/algo.js?v=e869abac31';
import * as som from './tabs/som.js?v=e869abac31';
import * as q from './tabs/q.js?v=e869abac31';
import * as attn from './tabs/attn.js?v=e869abac31';
import * as bench from './tabs/bench.js?v=e869abac31';
import * as about from './tabs/about.js?v=e869abac31';

const TABS = { compare, algo, som, q, attn, bench, about };

S.model = new AttentionModel(pretrained.cfg);
S.model.load(pretrained);
S.modelTag = `事前学習済み (n=${pretrained.n}, ${pretrained.steps} step)`;
S.pretrained = pretrained;

const $ = (id) => document.getElementById(id);
function apply() { setInstance(+$('g-n').value, +$('g-seed').value, $('g-kind').value); }
$('g-new').onclick = apply;
$('g-rand').onclick = () => { $('g-seed').value = 1 + Math.floor(Math.random() * 99999); apply(); };
for (const id of ['g-n', 'g-seed']) $(id).addEventListener('keydown', (e) => { if (e.key === 'Enter') apply(); });

let current = 'compare';
function show(name) {
  current = name;
  document.querySelectorAll('#tabs button').forEach((b) => b.classList.toggle('active', b.dataset.tab === name));
  document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t.id === 'tab-' + name));
  TABS[name].onShow?.();
  history.replaceState(null, '', '#' + name);
}
document.querySelectorAll('#tabs button').forEach((b) => (b.onclick = () => show(b.dataset.tab)));
window.addEventListener('resize', () => TABS[current].onShow?.());

const qs = new URLSearchParams(location.search);
if (qs.get('n')) $('g-n').value = qs.get('n');
if (qs.get('seed')) $('g-seed').value = qs.get('seed');
if (qs.get('kind')) $('g-kind').value = qs.get('kind');
for (const t of Object.values(TABS)) t.init?.();
apply();
const h = location.hash.slice(1);
show(TABS[h] ? h : 'compare');
