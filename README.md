# Visual 巡回 — TSP: 機械学習 vs アルゴリズム

巡回セールスマン問題 (TSP) を、**学習する 3 手法**と**古典アルゴリズム 3 手法**で解き比べ、
ML の学習過程を「経路と損失」だけでなく内部状態まで可視化する静的サイト。
すべてブラウザ内で計算し、外部ライブラリやビルドは不要（自動微分も自前実装）。

## 手法

| 区分 | 手法 | 可視化される中身 |
|---|---|---|
| アルゴリズム (学習なし) | ① 最近傍法（実装が最も容易） | 各ステップの候補・選んだ辺の長さ |
| アルゴリズム (学習なし) | ② 2-opt + Or-opt 局所探索 | 外す辺 / 張る辺、近傍操作の回数 |
| アルゴリズム (学習なし) | ③ 焼きなまし法 | 現在解と最良解、温度・受理率 |
| 問題ごとに学習 (教師なし学習則) | SOM（Kohonen リング） | ニューロン配置、近傍関数 h(r)、η・σ の減衰、勝利回数（死にニューロン）、量子化誤差 |
| 問題ごとに学習 (表形式 RL) | Q 学習 | Q 表ヒートマップ、訪問回数表、都市ごとの Q 行、argmax 方策の矢印、TD 誤差、ε |
| 事前学習して使い回し (深層 RL) | Attention モデル + REINFORCE | サンプル巡回と advantage、層ごとの勾配ノルム、方策エントロピー、ポインタ確率 (step×都市)、エンコーダ自己注意、埋め込みの PCA、重み行列 |

「問題ごとに学習」の 2 手法は学習則こそ機械学習だが、学ぶのはその 1 問だけで別の問題には使い回せない（実態は 1 問を解く反復最適化）。学んだことを別の問題に汎化させるのは Attention だけ。

n ≤ 20 では Held-Karp 動的計画法で厳密解も求め、比較の基準にする。
**注意: n=15〜20 は高負荷**（計算量 $O(n^2 2^n)$。端末によっては数秒、最大約 50MB のメモリを使う）。

**⚡ Boost mode**（比較タブのチェックボックス）をオンにすると、n>20 でも分枝限定法（Held-Karp 1-tree 下界 + 劣勾配法、Volgenant–Jonker 型分枝）で厳密解を求める。n に上限はないが計算時間はインスタンス次第で急増する（目安: n=50 で数秒以内、n=100 で数十秒〜数分以上）。打ち切ると最良巡回と証明済み下界の区間を表示する。厳密解はすべて Web Worker で計算するので画面は固まらない。

## タブ

- **比較**: 同一インスタンスで全手法を実行し、巡回長・最適 (最良) との差・実行時間を表示
- **アルゴリズム**: 3 手法の探索過程をコマ送り再生
- **ML① SOM / ML② Q学習 / ML③ Attention**: ブラウザ上でリアルタイムに学習し、内部状態を描画
- **ベンチマーク**: seed 固定の問題を多数解き、最適解に対する平均超過率 ± 95% 信頼区間・最適解率・順位の有意性を表示。「十分になるまで自動」モードあり（定義はタブ内に記載）
- **解説**: 公平性の注意点・元論文との違い・参考文献

URL パラメータでインスタンスを指定できる: `?n=50&seed=3&kind=cluster#compare`（`kind` = `uniform` / `cluster` / `circle`）

## ローカルで動かす

ES Modules を使うため `file://` では動かない。簡易サーバ経由で開く。

```bash
python3 -m http.server 8000
# → http://localhost:8000/
```

## GitHub Pages

Settings → Pages → *Deploy from a branch* → `main` / `/ (root)`。`.nojekyll` 同梱。

## 構成

```
index.html, css/style.css
js/core.js            乱数・インスタンス生成・距離
js/algos.js           最近傍法 / 2-opt+Or-opt / 焼きなまし / Held-Karp
js/exact.js           分枝限定法 (Boost mode)
js/exact_worker.js    厳密解用 Web Worker
js/bench_core.js      ベンチマーク共通部 (1 問の評価・統計・「十分」判定)
js/bench_worker.js    ベンチマーク用 Web Worker
js/ml/autodiff.js     最小の逆伝播ライブラリ (2 次元テンソル, Adam)
js/ml/attention.js    Attention モデル + REINFORCE トレーナー
js/ml/som.js          SOM
js/ml/qlearn.js       Q 学習
js/ml/pretrained_n20.js  事前学習済み重み (n=20)
js/tabs/*.js          各タブの UI と描画
js/draw.js            Canvas 描画 (折れ線・ヒートマップ・棒・散布)
tools/train_attention.js  事前学習スクリプト (Node 18+)
tools/selftest.js     全手法の解の妥当性チェック
tools/bench.js        ベンチマーク CLI (node tools/bench.js auto 10,15,20,25,30 / node tools/bench.js 100 20 cluster)
tools/stamp.js        キャッシュ対策: 全ファイル参照に ?v=<内容ハッシュ> を付与
```

### 更新時の手順

ファイルを変更したら commit 前に `node tools/stamp.js` を実行する（ブラウザ、特に iOS Safari が古い JS を使い続けるのを防ぐ）。

### 事前学習の再実行

```bash
node tools/train_attention.js 10000   # n=20, batch 16 × 8 samples
node tools/selftest.js
```

## 注意

- SOM と Q 学習はインスタンスごとに学習するため、比較タブの時間は学習込み。Attention は事前学習済みで推論時間のみ。
- Attention は n=20 で学習しているので、大きく異なる n では汎化性能を見ることになる（n=100 以上では大きく劣化する）。
- Q 学習は状態 = 現在の都市とした近似（訪問済み集合は行動マスクのみ）。都市数が増えると性能が落ちるのはこの設計上の限界。

## ライセンス

[MIT License](LICENSE) © 2026 shin2225
