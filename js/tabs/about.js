export function init() {
  document.getElementById('about').innerHTML = `
<h3>このサイトについて</h3>
<p>巡回セールスマン問題 (TSP: 全都市を 1 回ずつ訪れて戻る最短の巡回路を求める問題) を題材に、
<b>学習する 3 手法</b>と<b>古典アルゴリズム 3 手法</b>を同じインスタンスで比べる。学習する側はブラウザ上で実際に学習させ、
損失や経路だけでなく、ニューロン配置・Q 表・注意重み・ポインタ確率・埋め込み・勾配など内部状態を逐次描画する。
計算はすべて手元のブラウザ内で行い、ニューラルネットの自動微分も自前の小さな実装 (<code>js/ml/autodiff.js</code>) で外部ライブラリを使っていない。</p>

<h3>分類: 「問題ごとに学習」と「事前学習して使い回し」</h3>
<p>3 つの学習手法は、仕組み (学習則) で言えば教師なし学習・強化学習・深層強化学習だが、<b>何を学び、それを別の問題に使い回せるか</b>で見ると次のように分かれる。この軸のほうが比較の実態に合うので、サイトではこちらで分類している。</p>
<table class="tbl">
<tr><th>区分</th><th>手法</th><th>学ぶもの</th><th>別の問題への汎化</th><th>実態</th></tr>
<tr><td>学習なし</td><td>最近傍法 / 2-opt+Or-opt / 焼きなまし</td><td>—</td><td>—</td><td>1 問を解く構築法・探索</td></tr>
<tr><td>問題ごとに学習</td><td>SOM / Q学習</td><td>この 1 問の都市配置 / この 1 問専用の Q 表</td><td>できない</td><td>学習則を使った「1 問を解く反復最適化」。焼きなましと同じ土俵</td></tr>
<tr><td>事前学習して使い回し</td><td>Attention + REINFORCE</td><td>多数のランダム問題から「巡回の作り方」</td><td>できる</td><td>本来の意味の機械学習 (学習コストを前払いし、推論は速い)</td></tr>
</table>
<p>SOM と焼きなましの違いは、焼きなましが巡回 (離散的な順列) を直接動かし、乱数の揺らぎ exp(−Δ/T) で局所解を抜けるのに対し、SOM は連続的なニューロン位置を動かし、近傍幅 σ を縮める “目的関数をぼかしてから徐々に鋭くする” 操作で局所解を避ける点。σ の縮小は焼きなましの温度に相当し、SOM の近縁の elastic net (Durbin & Willshaw, 1987) はこれを決定論的アニーリングとして定式化している。</p>

<h3>手法一覧</h3>
<table class="tbl">
<tr><th>手法</th><th>種別</th><th>何を学習/探索するか</th><th>計算量の目安</th></tr>
<tr><td>最近傍法</td><td>構築法</td><td>未訪問の最近都市へ貪欲に移動</td><td>O(n²)</td></tr>
<tr><td>2-opt + Or-opt</td><td>局所探索</td><td>辺の張り替え・区間移動で改善がなくなるまで</td><td>1 パス O(n²)</td></tr>
<tr><td>焼きなまし法</td><td>メタヒューリスティック</td><td>悪化も確率的に受理しつつ冷却</td><td>反復回数 × O(1)〜O(n)</td></tr>
<tr><td>SOM (Kohonen)</td><td>問題ごとに学習 (教師なし学習則)</td><td>リング状ニューロンの位置 (2M 個の実数)</td><td>反復 × O(M)</td></tr>
<tr><td>Q 学習</td><td>問題ごとに学習 (表形式強化学習)</td><td>Q 表 (n×n)</td><td>エピソード × O(n²)</td></tr>
<tr><td>Attention + REINFORCE</td><td>事前学習して使い回し (深層強化学習)</td><td>約 1.9 万個のニューラルネット重み</td><td>推論 O(n²d)</td></tr>
</table>

<h3>比較の公平性について</h3>
<ul>
<li>SOM と Q 学習は<b>そのインスタンス専用に毎回学習</b>するため、計測時間は学習込み。</li>
<li>Attention モデルは<b>ランダムな n=20 のインスタンス群で事前学習</b>した重みを同梱しており (<code>tools/train_attention.js</code> で再生成可能)、比較タブの時間は推論 1 回分。学習と異なる n では汎化性能を見ることになる。</li>
<li>2-opt と焼きなまし法は最近傍法の解から開始する。n ≤ 20 では Held-Karp 動的計画法 (計算量 O(n²2ⁿ)) で厳密解を求めて基準とする。<b>n=15〜20 は高負荷</b>で、端末によっては数秒かかり最大約 50MB のメモリを使う。</li>
<li><b>⚡ Boost mode</b> をオンにすると、n>20 でも<b>分枝限定法</b> (Held-Karp の 1-tree 下界 + 劣勾配法、Volgenant–Jonker 型の分枝) で厳密解を求める。n に上限はないが、TSP は NP 困難なので時間はインスタンス次第で急増する (n=100 で数十秒〜数分以上)。打ち切った場合は「最良巡回 (上界)」と「証明済みの下界」を表示し、真の最適解がその区間にあることだけを主張する。</li>
<li>厳密解はいずれも Web Worker (別スレッド) で計算するので、計算中も画面は操作できる。</li>
<li>時間はブラウザと端末に依存する。数値は目安として見てほしい。</li>
</ul>

<h3>実装上の簡略化 (元論文との違い)</h3>
<ul>
<li>Attention モデル: Kool ら (2019) の構造を簡略化 (1 ヘッド・2 層・BatchNorm なし・グリンプスなし)。ベースラインは greedy rollout ではなく同一インスタンスでの K=8 サンプル平均 (POMO 型の共有ベースラインに近い)。</li>
<li>Q 学習: 状態を「現在の都市」だけにした近似で、訪問済み集合は行動マスクとしてのみ使う。Ant-Q (Gambardella & Dorigo, 1995) のような多エージェント化はしていない。</li>
<li>SOM: Angéniol ら (1988) のようなニューロンの生成・削除は行わず、固定数 M = 3n のリングで σ・η を幾何減衰させる。</li>
</ul>

<h3>参考文献</h3>
<ul class="small">
<li>W. Kool, H. van Hoof, M. Welling, "Attention, Learn to Solve Routing Problems!", ICLR 2019.</li>
<li>Y.-D. Kwon et al., "POMO: Policy Optimization with Multiple Optima for Reinforcement Learning", NeurIPS 2020.</li>
<li>O. Vinyals, M. Fortunato, N. Jaitly, "Pointer Networks", NeurIPS 2015.</li>
<li>R. J. Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement learning", Machine Learning 8, 1992.</li>
<li>T. Kohonen, "Self-organized formation of topologically correct feature maps", Biol. Cybern. 43, 1982 / B. Angéniol, G. de La Croix Vaubois, J.-Y. Le Texier, "Self-organizing feature maps and the travelling salesman problem", Neural Networks 1, 1988.</li>
<li>C. J. C. H. Watkins, P. Dayan, "Q-learning", Machine Learning 8, 1992 / L. M. Gambardella, M. Dorigo, "Ant-Q", ICML 1995.</li>
<li>G. A. Croes, "A method for solving traveling-salesman problems", Oper. Res. 6, 1958 (2-opt) / I. Or, PhD thesis, Northwestern Univ., 1976 (Or-opt).</li>
<li>R. Durbin, D. Willshaw, "An analogue approach to the travelling salesman problem using an elastic net method", Nature 326, 1987.</li>
<li>S. Kirkpatrick, C. D. Gelatt, M. P. Vecchi, "Optimization by simulated annealing", Science 220, 1983.</li>
<li>M. Held, R. M. Karp, "A dynamic programming approach to sequencing problems", J. SIAM 10, 1962.</li>
<li>M. Held, R. M. Karp, "The traveling-salesman problem and minimum spanning trees", Oper. Res. 18, 1970 / Part II, Math. Programming 1, 1971 (1-tree 下界).</li>
<li>T. Volgenant, R. Jonker, "A branch and bound algorithm for the symmetric traveling salesman problem based on the 1-tree relaxation", Eur. J. Oper. Res. 9, 1982.</li>
</ul>`;
}
