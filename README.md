# ことば算（kotobazan）

単語ベクトルの足し算・引き算で作った式の答えを当てる、Discord の言葉遊び Bot です。
Bot が `A + B = ?` や `A - B = ?` という問題を自動で作り、プレイヤーが漢字2文字の熟語で答えます。
完全一致ではなく、式のベクトルに近いことばなら正解になります。

```
/quiz
→ 🧩 第1問
   三男 + 長男 = ?

（チャンネルに「次男」と投稿）
→ 🎉 リアクション
→ 🎉 正解！ 「次男」（似ている度 98.2%）
   いちばん近いことば: 次男
   ほかの正解: 四男
```

## あそびかた

1. `/quiz` で問題を出す
2. 答えの漢字2文字をそのままチャンネルに送る（`/answer` は答えを見るコマンド）
3. リアクションで結果が出る
   - 🎉 正解 / 😯 おしい / 💦 ざんねん
4. 正解すると、ほかの正解もチャンネルに投稿される

- 拾われるのは `/quiz` のあと、そのチャンネルの**人の発言20件**まで
- 別の `/quiz` を出すと、前の問題は終了
- `/answer` … いまの問題の答えを見る（降参。見るとその問題は終了）
- `/help` … あそびかたを本人にだけ表示
- 式は足し算（`+`）と引き算（`-`）がある。引き算は「`A` の仲間のうち、`B` と
  同じ分野の反対側の熟語」が正解（例: `上院 - 定例 = 下院`、`軽巡 - 機雷 = 重巡`）
- 式に使われたことば（例の「三男」「長男」）は答えにできない
- 辞書にない熟語は 💦 になる
- 正解判定はコサイン類似度。問題ごとに「いちばん近いことば」から 0.12 以内なら正解
  （下限 0.62。引き算は 0.05 以内・下限 0.60）。完全一致でなくても意味が近ければ正解
- 式の向きには届かなくても、式のことばと漢字を共有していて、そのことばの近くにある
  答えも正解になる（下の「近傍での受理」）

## 仕組み

1. モデル（単語ベクトル）から、中心語 C の近傍語 A, B を選ぶ
2. `A + B` のベクトルが C に十分近くなる組み合わせを探して問題にする
3. 式のベクトル = `正規化(A) + 正規化(B)` を正規化
4. 語彙全体とのコサイン類似度を計算し、式の語を除いた 1 位を「いちばん近いことば」にする
5. 投稿された語のベクトルとの類似度が、1 位から 0.12 以内なら正解

そのサーバーで最初の問題は seed（`三男 + 長男` など）。自動生成に失敗したときも、
用意した 6 問にフォールバックします。seed は再起動しても偏らないよう順に回します。

引き算（`A - B`）は、差 `A - B` 単体の近傍がノイズになる（1 位でも類似度 0.2〜0.3）。
そこで A と B の共通方向 `c = 正規化(A + B)` を差に足し、クラスタへ戻したベクトルを
式のベクトルにします。

```
v = 正規化((A - B) + c)
```

`v` の近傍を答えにして、正解ラインは 1 位から 0.05 以内（下限 0.60）。共通方向を
足すことで、差の向きを保ったまま「A の仲間の反対側」に着地します。差だけを使う案や、
共通部分を抜くだけの案は実測で精度が出なかったため採用していません（下の実測値）。

さらに、事故（別の話題を混ぜた式・A と無関係な答え）を減らすため、引き算の出題には
2 つのゲートを置いています。

- `cos(A, B) >= 0.30` — A と B が遠すぎる式を捨てる（`人妻 - 火曜` のような組み合わせ）
- 答えが A と漢字を 1 つ以上共有する — 答えが A の家族であることを保証する

近傍ペアのうち両方を通るのは約 6%。引き算で問題が作れないときは足し算に戻ります。

実際に遊んだ記録（2026-12-20）から、次の 3 つも直しています。

- **答えの難語フィルタ** — 頻度順位が `ANSWER_MAX_RANK`（5,000 位）より下の語は答えに
  しない。「子嚢」「担子」「艦尾」「当校」のような難語が答えになる問題を捨てる。
  上限を入れると自動生成の失敗（seed へのフォールバック）は 1% から 2% に増えるだけ
- **近傍での受理** — 式の向きでは届かなくても、式のどちらかの語と漢字を共有し、
  その語の近傍 `ALT_NEIGHBOUR_K`（100 位）以内で、式とのコサインが
  `ALT_MIN_EXPRESSION_SIMILARITY`（0.35）以上なら正解にする。実プレイで
  「異母 - 相続」への「実母」、「本校 - 学内」への「校内」、「正解 - 毎回」への
  「回答」が弾かれていたため
- **出題の重複防止** — 最近出した式と問番号を状態ファイル（既定
  `data/quiz_state.json`）に残す。再起動のたびに同じ `三男 + 長男` から始まるのを防ぐ

出題は**漢字2文字の熟語だけ**に限定しています（辞書も2文字熟語のみ）。
`曲` `賞` `川` のような汎用すぎる答え、英字・数字混じりの語、ひらがな2文字以下は除外します。

## コマンド

| コマンド | 説明 |
| --- | --- |
| `/quiz` | 問題を出す（投稿で答える窓が開く） |
| `/answer` | いまの問題の答えを見る（降参） |
| `/help` | あそびかたを本人にだけ表示する |

## 構成

```
config/config.toml     設定（モデルのパス）
src/kotobazan/
  bot.py               Discord の入口（/quiz、/answer、/help、投稿の拾い上げ）
  quiz.py              問題の自動生成・答えの判定（Discord 非依存）
  model.py             load_model()（モデル形式を知っている唯一の場所）
  config.py            設定の読み込み
  help_text.py         /help の文面

build_model.py         Wikipedia → 学習 → words.json + matrix.npy
scripts/export_vocab.py      学習済みモデルから辞書だけ作り直す
scripts/eval_model.py        出来たモデルを評価セットで採点する
scripts/eval_subtraction.py  引き算（A - B）を評価セットで採点する
scripts/collect_enum_sentences.py  生テキストから列挙文を集める（実験用）
scripts/bench.py             モデル読み込み・計算時間の計測
eval/analogies.json          評価用のアナロジー50問
eval/subtractions.json       評価用の引き算38問
eval/neighbors.json          評価用の近傍30語
tests/                       クイズの判定・Discord 非依存の結合テスト
LICENSE                      MIT（コードのみ。モデルは CC BY-SA 4.0）
```

chiVe からの変換（`scripts/build_model.py`）と stoplist の後付け
（`scripts/apply_stopwords.py`）は master から外し、`legacy-model` ブランチに
保存しています（説明は `LEGACY.md`）。

## セットアップ

Python 3.11 以上が必要です（開発機は 3.13/3.14、Pi は 3.13）。

```bash
cd kotobazan
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

### 1. Discord Bot の準備

1. [Discord Developer Portal](https://discord.com/developers/applications) で Application を作成
2. Bot タブでトークンを発行し、**Privileged Gateway Intents の
   MESSAGE CONTENT INTENT を ON** にする（チャンネルへの投稿を答えとして読むため必須。
   OFF のままだと起動時にエラーで止まります）
3. OAuth2 → URL Generator で `bot` と `applications.commands` を選び、招待 URL でサーバーに追加

```bash
cp .env.example .env
# .env に DISCORD_TOKEN=... を書く（コードには書かない）
```

開発中は `.env` の `DEV_GUILD_ID` にサーバー ID を入れると、スラッシュコマンドがすぐ反映されます。
未設定ならグローバル登録になり、Discord 側への反映に時間がかかることがあります。

### 2. モデルを用意する

モデルは `words.json`（語彙）と `matrix.npy`（L2 正規化済み float32 行列）の組です。
`data/` は Git 管理外なので、次のどれかで用意します。

**A. 出来上がったモデルを置く**（配布物を使う場合）

`words.json` と `matrix.npy` を `data/wiki_kanji2/` に置くだけです。

**B. 学習済みベクトルから辞書だけ作り直す**（数秒）

`wiki_ja.kv`（Word2Vec の全語彙 31.5 万語）があれば、辞書の条件を変えるだけで済みます。

```bash
# 漢字2文字の熟語を頻度順に 20,000 語（いまの設定）
.venv/bin/python scripts/export_vocab.py \
    --src data/wiki_1m_tuned --dst data/wiki_kanji2 --kanji2 --limit 20000

# 普通名詞を 50,000 語（切り替えの例）
.venv/bin/python scripts/export_vocab.py \
    --src data/wiki_1m_tuned --dst data/wiki_50k --limit 50000
```

**C. Wikipedia から一から作る**（数時間）

```bash
# いまのモデルの条件（全記事 × 各2万文字、10エポック、window 10、negative 15）
.venv/bin/python build_model.py --articles 1400000 --max-chars 20000 \
    --epochs 10 --window 10 --negative 15 --output data/wiki_1m_tuned

# スモーク（2,000 記事）
.venv/bin/python build_model.py --articles 2000 --output data/wiki_smoke
```

- 出典: Hugging Face `wikimedia/wikipedia`、設定 `20231101.ja`、ライセンス **CC BY-SA 4.0**
- 分かち書き: SudachiPy（C モード、`normalized_form()`）。名詞・動詞・形容詞のみ
  （数詞・固有名詞・代名詞は除外）
- 形式語・百科事典の定型語（`こと` `放送` `作品` など 123 語）と、1 文字の英数字・記号を除去
- 学習: gensim Word2Vec（skip-gram、300 次元、min_count 10）。`--epochs` / `--window` /
  `--negative` で調整できる
- 出力: `words.json` + `matrix.npy`（Bot 用）、`mat.npy`（同じ内容）、`wiki_ja.kv`、
  `corpus.txt`、`nouns.json`、`meta.json`
- 再実行: `corpus.txt` と `nouns.json` が両方あれば学習から再開。片方だけなら削除して
  やり直し。`--force-tokenize` で強制再生成

### 3. 出来たモデルを評価する

```bash
.venv/bin/python scripts/eval_model.py --model data/wiki_kanji2
```

`eval/analogies.json`（50問）と `eval/neighbors.json`（30語）で、アナロジーの
top-1 / top-5 / MRR と近傍の recall@10 を出します。`--json` で結果を保存できます。

引き算は別の評価セットで測ります（`A - B` で、3つのうち残りの1つを当てる38問）。

```bash
.venv/bin/python scripts/eval_subtraction.py --model data/wiki_kanji2 --b-dependence
```

`--b-dependence` を付けると、引く語を差し替えたときに 1 位の答えが変わるかも出ます。

### 4. 起動

```bash
.venv/bin/python -m kotobazan
# または
.venv/bin/kotobazan
```

起動時にモデルを 1 回読み、正規化済み行列をメモリに保持します（以後の計算は行列積だけ）。

## 設定

`config/config.toml`:

```toml
[model]
dir = "data/wiki_kanji2"   # words.json + matrix.npy のディレクトリ（.npz 1 ファイルでも可）
```

クイズの判定値は `src/kotobazan/quiz.py` の定数・引数で調整します。

- `QUIZ_OPERATORS`（環境変数、既定 `+-`）— 出題する演算子。`+` だけにすると足し算のみ
- `min_similarity`（既定 0.62）— 正解とみなす類似度の下限
- `accept_margin`（既定 0.12）— 「いちばん近いことば」からどれだけ離れても許すか
- `MIN_TOP_SIMILARITY`（既定 0.80）— 問題として採用する最低限の近さ
- `SUB_MIN_TOP_SIMILARITY`（既定 0.75）— 引き算の問題として採用する最低限の近さ
- `SUB_ACCEPT_MARGIN`（既定 0.05）/ `SUB_MIN_ACCEPT`（既定 0.60）— 引き算の正解ライン
- `SUB_MIN_OPERAND_SIMILARITY`（既定 0.30）— A と B の意味の近さの下限（ゲート1）
- `SUB_ANSWER_SHARES_KANJI`（既定 True）— 答えが A と漢字を共有することを要求（ゲート2）
- `MIN_SUM_SIMILARITY`（既定 0.80）— `A + B` が中心語にどれだけ近いか（下げるほど問題が作られやすい）
- `MIN_ANSWER_RANK`（既定 1,000）— これより頻度が高い語は答えにしない（汎用語の排除）
- `ANSWER_MAX_RANK`（既定 5,000）— これより頻度が低い語は答えにしない（難語の排除。0 で無効）
- `ALT_NEIGHBOUR_K` / `ALT_MIN_NEIGHBOUR_SIMILARITY` / `ALT_MIN_EXPRESSION_SIMILARITY`
  （既定 100 / 0.40 / 0.35）— 近傍で答えを受理する条件。`ALT_NEIGHBOUR_K=0` で無効
- `ALT_REQUIRES_SHARED_KANJI`（既定 True）— 近傍で受理する答えが式のことばと漢字を共有することを要求
- `QUIZ_STATE_PATH`（環境変数、既定 `data/quiz_state.json`）— 出題の状態ファイル
- `HUB_LIMIT` / `COMMON_LIMIT` / `TOP_WORD_LIMIT` — 出題に使う語の頻度範囲
- `KANJI2_ONLY`（既定 True）— 出題語と答えを漢字2文字に限定

チャンネル投稿の扱いは `src/kotobazan/bot.py` の `MESSAGE_WINDOW`（既定 20）と
リアクションの絵文字で変えられます。

## モデルの差し替え方

Bot のコードは触りません。次のどちらかを用意して、`config.toml` の `[model] dir` を
その場所に変えるだけです。

1. ディレクトリ: `words.json`（文字列の JSON 配列）+ `matrix.npy`（`(語彙数, 次元数)`）
2. 単一ファイル: `.npz` に `words` と `matrix` を格納

正規化は `load_model()` が読み込み時に 1 回行うので、保存時に正規化されていなくても構いません。
読み込み時に重複語は先頭だけ残し、行数と単語数の不一致・ゼロベクトルはエラーにします。

## テスト

```bash
.venv/bin/python -m pytest tests/ -q
```

- 答えの判定（近い答えは正解、遠い答えは不正解、式の語は拒否）
- 複合語（`・` 区切り）の扱い
- 辞書にない語・空文字・長すぎる答えのエラー
- 問題の自動生成、seed へのフォールバック、問題番号
- Discord に接続しない `/quiz` / `/answer` の結合テスト
- チャンネル投稿の拾い上げ（リアクション3段階・窓の消費・答えの表示）

実際の Discord 接続（コマンド登録・ephemeral の見え方・レート制限）は手元のサーバーで確認してください。

## これまでの経緯

開発中の判断と、その根拠になった実測を残します。結論だけ先に書くと、**300 次元・
10 エポック・window 10・negative 15 で学習したモデルを、漢字2文字 20,000 語に絞って
使う**のが今の形です。次元を増やす・列挙文を強調する・triple learning は、試したか
検討したうえで採用していません。

### 2026-12-18: chiVe から自前モデルへ

- 最初は chiVe v1.3 mc90（配布のテキスト形式）から名詞を抜き出していた
- 語彙が遊びに合わなかった（漢字2文字の熟語が少なく、固有名詞やカタカナ語が多い）。
  Wikipedia 日本語から自分で学習する方針に変えた
- SudachiPy（C モード）で分かち書きし、名詞・動詞・形容詞だけを残す。数詞・固有名詞・
  代名詞は除外。形式語と百科事典の定型文（「放送」「発売」など 123 語）は stoplist で落とす
- 配布モデルは 431 MB あったが、いまのモデルは 24 MB（20,000 語 × 300 次元）

### 2026-12-19: 学習条件の比較

同じ評価セットで、条件を 1 つずつ変えて測った。

| 条件 | アナロジー top-1 |
| --- | --- |
| 1M 記事 × 冒頭 2,000 字 / 5 エポック | 54% |
| ＋ stoplist | 58% |
| 全記事 × 冒頭 20,000 字 / 5 エポック | 56% |
| ＋ 10 エポック / window 10 / negative 15 | **60%（採用）** |

初回の学習は 34,495,581 文・10 エポックで 3 時間 7 分（15 workers）。

### 2026-12-19: 引き算 `A - B` の実装

- 差 `A - B` 単体はノイズ（1 位でも類似度 0.2〜0.3、正解率 26%）
- 完成スコア `B + x ≈ A` は 52.6%
- 共通方向 `c = 正規化(A + B)` を足した `(A - B) + c` が 68.4%（採用）
- 出題ゲート（話題の近さ 0.30・答えが A と漢字共有）で、近傍ペアの通過は 6.1%

ゲートを入れても、次の実プレイで不満が出た。

### 2026-12-19〜20: 実プレイで見つかった不満

10 問のプレイ記録（Discord の履歴）から:

- 引く語が意味を持たない — `本校 - 学内`、`異母 - 相続`、`正解 - 毎回`
- 答えが難語 — `子嚢`、`担子`、`艦尾`、`当校`
- 意味の通る答えが不正解 — `異母 - 相続` への「実母」、`正解 - 毎回` への「不正解」
- 再起動のたびに `三男 + 長男` から始まる（seed の先頭を固定していたため）

### 2026-12-20: 効かなかった実験

| 実験 | 結果 | 判断 |
| --- | --- | --- |
| 100 次元（10 エポック） | top-1 54% / top-5 64% | 300 次元に負ける |
| 600 次元（10 エポック） | top-1 60% / top-5 80%、学習 4 時間 51 分 | 300 次元とほぼ同じ。時間が 55% 増えるだけ |
| 列挙文を 8 倍（300 次元・10 エポック） | top-1 58% / top-5 72%、引き算 top-1 60.5% | tuned（60% / 78% / 68.4%）より悪化 |

- 次元は 300 のまま。600 は誤差の範囲で、コストに見合わない
- 列挙は、corpus に句読点が残っていないため生テキストを取り直し、20 万記事から
  58 万行を集めて 8 倍にした（`scripts/collect_enum_sentences.py`）。仮説は支持されず
- triple learning（三つ組の損失）と 3 項アナロジーは未実施。ラベル作成のコストが
  大きく、次元・列挙で外しているので優先度は低いと判断
- 結果として、いまのモデルは `wiki_1m_tuned` の 300 次元のまま。Bot が読むのは
  そこから漢字2文字を書き出した `wiki_kanji2`

### 2026-12-20: 実プレイの不満への対処（現行）

- 答えの難語フィルタ（`ANSWER_MAX_RANK = 5,000`。生成の失敗は 1% → 2%）
- 近傍での受理（漢字共有 + 近傍 100 位 + 式と 0.35 以上）
- 状態ファイル `data/quiz_state.json` に最近の式と問番号を残す
- 残っている弱点は引き算の「引く語」。話題の近さしか見ておらず、`換装` `占領`
  のような「同じ分野だが式を作らない語」が通る。対義ペア表でゲートを足す案
  （ゲート3）は未実施

## 実測値

計測日 2026-12-19。モデルは `data/wiki_kanji2`（漢字2文字 20,000 語、300 次元、
行列 23 MB）。参考として、辞書を 50,000 語にしたときの値も併記します。

| 環境 | モデル読み込み | 起動直後 RSS | 問題生成（目安） |
| --- | --- | --- | --- |
| 開発 PC / 20,000 語 | 0.02 秒 | 90 MB | 16〜35 ms |
| 開発 PC / 50,000 語 | 0.06 秒 | 128 MB | 70 ms 前後 |

- 問題生成は、モデルの行列積（語彙数 × 300）を数回含む。`/quiz` は `asyncio.to_thread` で実行する
- 起動直後 RSS は、discord.py を import した Bot プロセスがモデル読み込み直後に
  `/proc/self/status` を読んだ値（`VmRSS`）

モデルの品質（`scripts/eval_model.py`、評価セットは 2026-12-19 時点）:

| モデル | アナロジー top-1 | top-5 | MRR | 近傍 recall@10 |
| --- | --- | --- | --- | --- |
| 1M 記事 × 2,000 字 / 5 エポック | 54.0% | 70.0% | 0.606 | 25.0% |
| ＋ stoplist | 58.0% | 78.0% | 0.652 | 27.0% |
| 全記事 × 20,000 字 / 5 エポック | 56.0% | 76.0% | 0.629 | 27.7% |
| ＋ 10 エポック / window 10 / negative 15 | **60.0%** | 78.0% | 0.648 | **31.1%** |

引き算の品質（`scripts/eval_subtraction.py`、`data/wiki_kanji2`、38問）:

| 式 | top-1 | top-5 | MRR |
| --- | --- | --- | --- |
| 差 `A - B` のまま | 26.3% | 26.3% | — |
| 完成スコア `B + x ≈ A`（旧） | 52.6% | 81.6% | 0.651 |
| **(A - B) + c（現行）** | **68.4%** | 86.8% | 0.753 |

評価セットは「3つのうち残りの1つ」を当てる形なので、クラスタの当てっこに近い面が
あります（参考: 同じ問題を `A + B` の近傍で解くと top-1 84%）。差の方向そのものを
問う評価は、2項では答えが一意に決まらないため作っていません。

引き算の出題ゲート（近傍ペア 2,496 組で実測）:

| ゲート | 通過 |
| --- | --- |
| `cos(A, B) >= 0.30` | 67% |
| 答えが A と漢字共有・1位 >= 0.75 | 9% |
| 両方 | 6.1% |

## Raspberry Pi 4B で動かす

`ssh pi` の共用サーバーに置く場合の例です（systemd 登録は sudo が必要なので本人が行います）。

```bash
# 開発機から
ssh pi 'mkdir -p ~/services/kotobazan'
rsync -av --exclude .venv --exclude .git --exclude data ./ pi:~/services/kotobazan/
rsync -av data/wiki_kanji2/ pi:~/services/kotobazan/data/wiki_kanji2/
ssh pi 'cd ~/services/kotobazan && python3 -m venv .venv && .venv/bin/pip install -e .'
```

`~/services/kotobazan/.env` に `DISCORD_TOKEN` を置いて起動します。
共用機なので systemd の drop-in で `CPUWeight` / `MemoryMax` / `TasksMax` を付けてください
（例: `MemoryMax=512M`、`TasksMax=64`）。

`ssh pi` の設定が壊れて `Bad owner or permissions on .../ssh_config.d/...` になる場合は、
`ssh -F /dev/null -i ~/.ssh/id_ed25519_pi inuchnt@<Pi の IP>` で回避できます
（rsync が無い環境では `tar -czf - . | ssh ... 'tar -xzf - -C 転送先'` でも可）。

## ライセンス・出典

- いまのモデルの元データ: 日本語 Wikipedia（`wikimedia/wikipedia` 20231101.ja）、
  **CC BY-SA 4.0**。作ったモデルはその派生物として同じライセンスで扱うのが筋です
- 生成・評価スクリプト: このリポジトリ（MIT、<https://github.com/inuchntUwU/kotobazan>）
- 旧モデル: chiVe v1.3 mc90（Copyright (c) 2024 Works Applications Co., Ltd.、
  Apache License 2.0）。配布元 <https://github.com/WorksApplications/chiVe>
- 引用（chiVe を使う場合）: 真鍋陽俊ほか「複数粒度の分割結果に基づく日本語単語分散表現」NLP2019

## 既知の制約

- 最近の式と問番号は状態ファイル（既定 `data/quiz_state.json`）に残ります。
  チャンネル投稿を答えとして拾う窓はメモリ上だけで、再起動すると閉じます
- DM では使えません（問題をサーバーごとに持つため）
- 答えられるのは**辞書にある漢字2文字の熟語**だけです。`大学院` のような3文字語は
  「辞書にない」になります（辞書にあれば、完全一致でなくても近ければ正解）
- 問題はモデルから自動生成するため、意味が取りにくい組み合わせが出ることがあります
- 引き算の「引く語」は話題の近さしか見ていないため、`本校 - 学内` のように
  式の意味が薄い問題が出ることがあります（対義ペアでの制限は未実施）
- 式に使ったことばは答えにできません（仕様）
- 同名の相槌（`了解` `確認` など）も2文字熟語なので、雑談中に 💦 が付くことがあります
- 旧ゲーム（お題当て）のコードは削除しました。必要なら `legacy-game` ブランチに
  残っています（`git switch legacy-game`）
