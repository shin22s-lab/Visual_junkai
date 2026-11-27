// キャッシュ対策: 全ファイル参照に ?v=<内容ハッシュ> を付ける (更新のたびに実行してから commit)
//   node tools/stamp.js
// ブラウザ (特に iOS Safari) が古い JS と新しい HTML を混ぜて使うのを防ぐ。
// 全ファイルで同じ版文字列を使うので、同じモジュールが二重に読み込まれることはない。
import fs from 'fs';
import path from 'path';
import crypto from 'crypto';
const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const files = [];
(function walk(d) { for (const f of fs.readdirSync(d)) { const p = path.join(d, f); if (fs.statSync(p).isDirectory()) walk(p); else if (/\.(js|css)$/.test(f)) files.push(p); } })(path.join(root, 'js'));
files.push(path.join(root, 'css', 'style.css'));
const strip = (s) => s.replace(/\?v=[0-9a-f]+/g, '');
const h = crypto.createHash('sha1');
for (const f of [...files, path.join(root, 'index.html')].sort()) h.update(strip(fs.readFileSync(f, 'utf8')));
const v = h.digest('hex').slice(0, 10);
const re = /((?:from\s+|import\s*\(\s*|new URL\(\s*)['"])(\.{1,2}\/[^'"?]+\.js)(?:\?v=[0-9a-f]+)?(['"])/g;
let changed = 0;
for (const f of files.filter((x) => x.endsWith('.js'))) {
  const s = fs.readFileSync(f, 'utf8'), t = s.replace(re, `$1$2?v=${v}$3`);
  if (t !== s) { fs.writeFileSync(f, t); changed++; }
}
const ip = path.join(root, 'index.html');
let html = fs.readFileSync(ip, 'utf8');
html = html.replace(/(href="css\/style\.css)(?:\?v=[0-9a-f]+)?"/, `$1?v=${v}"`).replace(/(src="js\/app\.js)(?:\?v=[0-9a-f]+)?"/, `$1?v=${v}"`);
fs.writeFileSync(ip, html);
console.log('version', v, 'js files rewritten', changed);
