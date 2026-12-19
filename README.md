# ことば算（kotobazan）

単語ベクトルの足し算で作った式の答えを当てる、Discord の言葉遊び Bot です。
Bot が `A + B = ?` という問題を自動で作り、プレイヤーがことばで答えます。
完全一致ではなく、式のベクトルに近いことばなら正解になります。

```
/quiz
→ 🧩 第1問
   アメリカ + 大統領 = ?

/answer kotoba:ドナルド・トランプ
→ 🎉 正解！ 似ている度 70.7%（1回目）
   いちばん近いことば: トランプ大統領
```

## あそびかた

1. `/quiz` で問題を出す
2. `/answer kotoba:ドナルド・トランプ` のように答える
3. 正解すると、いちばん近かったことばが発表される。次の問題は `/quiz` で出る

- 式に使われたことば（例の「アメリカ」「大統領」）は答えにできない
- 1 ことばでなく「ドナルド・トランプ」のような組み合わせも OK（`・` やスペースで区切る）
- 辞書にないことばはエラーになり、どのことばか教えてくれる
- 正解判定はコサイン類似度。問題ごとに「いちばん近いことば」から 0.12 以内なら正解
  （下限 0.62）。つまり、完全一致でなくても意味が近ければ正解

## 仕組み

1. モデル（単語ベクトル）から、共通語 C の近傍語 A, B を選ぶ
2. `A + B` のベクトルが C に十分近くなる組み合わせを探して問題にする
3. 式のベクトル = `正規化(A) + 正規化(B)` を正規化
4. 語彙全体とのコサイン類似度を計算し、式の語を除いた 1 位を「いちばん近いことば」にする
5. 答えのベクトル（複数語なら足して正規化）との類似度が、1 位から 0.12 以内なら正解

最初の問題は `アメリカ + 大統領`（答えの例: `トランプ大統領`、`ドナルド・トランプ` も正解）。
自動生成に失敗したときは、用意した問題にフォールバックします。

## コマンド

| コマンド | 説明 |
| --- | --- |
| `/quiz` | 問題を出す |
| `/answer kotoba:...` | 問題に答える |
| `/help` | あそびかたを本人にだけ表示する |

## 構成

```
config/config.toml     設定（モデルのパス）
config/topics.txt      旧ゲーム（お題当て）のお題リスト。今は未使用
src/kotobazan/
  bot.py               Discord の入口（/quiz、/answer、/help）
  quiz.py              問題の自動生成・答えの判定（Discord 非依存）
  model.py             load_model()（モデル形式を知っている唯一の場所）
  config.py            設定の読み込み
  help_text.py         /help の文面
  expression.py        旧ゲームの式パーサ。今は未使用
  game.py              旧ゲームの本体。今は未使用
  scoring.py           旧ゲームの順位 → 一致率。今は未使用
  topics.py            旧ゲームのお題読み込み。今は未使用

build_model.py         Wikipedia → words.json + matrix.npy（Wikipedia 版モデル）
scripts/build_model.py chiVe → words.json + matrix.npy の変換
scripts/validate_topics.py 旧ゲームのお題検証。今は未使用
scripts/bench.py      モデル読み込み・計算時間の計測
docs/playguide.md     プレイヤー向け案内文
tests/                クイズの判定・Discord 非依存の結合テスト
```

## セットアップ

Python 3.11 以上が必要です（開発機は 3.13/3.14、Pi は 3.13）。

```bash
cd kotobazan
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

### 1. Discord Bot の準備

1. [Discord Developer Portal](https://discord.com/developers/applications) で Application を作成
2. Bot タブでトークンを発行（**Message Content Intent は不要**）
3. OAuth2 → URL Generator で `bot` と `applications.commands` を選び、招待 URL でサーバーに追加

```bash
cp .env.example .env
# .env に DISCORD_TOKEN=... を書く（コードには書かない）
```

開発中は `.env` の `DEV_GUILD_ID` にサーバー ID を入れると、スラッシュコマンドがすぐ反映されます。
未設定ならグローバル登録になり、Discord 側への反映に時間がかかることがあります。

### 2. モデルを作る

仮モデルは chiVe v1.3 mc90（Sudachi + CommonCrawl、300 次元、Apache License 2.0）です。
配布・ライセンスの確認先: <https://github.com/WorksApplications/chiVe>

```bash
# 公式のテキスト形式をダウンロードして、名詞・頻度上位 5 万語に絞る
uv pip install --python .venv/bin/python -e ".[build]"
.venv/bin/python scripts/build_model.py --limit 50000 --output data/model
```

`data/model/` に次の 3 ファイルができます（Git には入れません）。

- `words.json` — 単語リスト
- `matrix.npy` — L2 正規化済み float32 行列（語彙数 × 300）
- `meta.json` — 出典・ライセンス・変換条件

語彙の絞り込み:

- SudachiPy で名詞と判定できる語だけ（非自立名詞・数詞・接尾辞は除外）
- 英字・数字・記号だけの語（URL 片、数字、コード片）は除外
- chiVe のファイル行順（word2vec の語彙順で、先頭ほど高頻度）の先頭から採用

#### Wikipedia 版モデルを作る場合

リポジトリ直下の `build_model.py` で、日本語 Wikipedia からモデルを作れます。
chiVe 版とは別のディレクトリに出力し、`config.toml` の `[model] dir` を切り替えて使います。

```bash
# 本番（先頭 100,000 記事 × 各 2,000 文字）
.venv/bin/python build_model.py --articles 100000 --max-chars 2000 --output data/wiki_model

# スモーク（2,000 記事）
.venv/bin/python build_model.py --articles 2000 --output data/wiki_smoke
```

- 出典: Hugging Face `wikimedia/wikipedia`、設定 `20231101.ja`、ライセンス **CC BY-SA 4.0**
- 分かち書き: SudachiPy（C モード、`normalized_form()`）、名詞・動詞・形容詞のみ
  （数詞・固有名詞・代名詞は除外）
- 出力: `words.json` + `matrix.npy`（Bot 用）、`mat.npy`（同じ内容）、`wiki_ja.kv`、
  `corpus.txt`、`nouns.json`、`meta.json`
- 再実行: `corpus.txt` と `nouns.json` が両方あれば学習から再開。片方だけなら削除して
  やり直し。`--force-tokenize` で強制再生成
- 詳しい条件・検証結果・ライセンスは `data/wiki_model/README.md` を参照

Bot から使うには、`config/config.toml` の `[model] dir` を次のように変えます
（このリポジトリでは `config.toml` 自体は変更していません）。

```toml
[model]
dir = "data/wiki_model"
```

### 3. 起動

```bash
.venv/bin/python -m kotobazan
# または
.venv/bin/kotobazan
```

起動時にモデルを 1 回読み、正規化済み行列をメモリに保持します（以後の計算は行列積だけ）。
`/help` を送ると、あそびかたの案内が本人にだけ表示されます。

## 設定

`config/config.toml`:

```toml
[model]
dir = "data/model"   # words.json + matrix.npy のディレクトリ（.npz 1 ファイルでも可）
```

クイズの判定値は `src/kotobazan/quiz.py` の次の定数・引数で調整します。

- `min_similarity`（既定 0.62）— 正解とみなす類似度の下限
- `accept_margin`（既定 0.12）— 「いちばん近いことば」からどれだけ離れても許すか
- `MIN_TOP_SIMILARITY`（既定 0.80）— 問題として採用する最低限の近さ
- `HUB_LIMIT` / `COMMON_LIMIT` — 問題に使う語の頻度範囲

`[game]` セクションと環境変数 `KOTOBZAN_TOPICS_FILE` / `KOTOBZAN_THRESHOLD` /
`KOTOBZAN_VOCAB_LIMIT` は旧ゲーム用です。今のクイズでは使いません。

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
- 複合語（`ドナルド・トランプ` のような `・` 区切り）の扱い
- 辞書にない語・空文字・長すぎる答えのエラー
- 問題の自動生成、seed へのフォールバック、問題番号
- Discord に接続しない `/quiz` / `/answer` の結合テスト
  （`/quiz` は defer してから `to_thread` で生成、`/answer` は即時返信）
- ヘルプ文面の長さとコマンド定義

実際の Discord 接続（コマンド登録・ephemeral の見え方・レート制限）は手元のサーバーで確認してください。

## 実測値

計測日 2026-12-18。モデルは chiVe v1.3 mc90 を名詞 50,000 語に絞ったもの
（300 次元、行列 57.2 MB、`words.json` + `matrix.npy`）。

| 環境 | モデル読み込み | 起動直後 RSS | 問題生成（目安） |
| --- | --- | --- | --- |
| 開発 PC（Python 3.13.15） | 0.06 秒 | 121 MB | 26〜183 ms（10 回の平均 97 ms） |
| Raspberry Pi 4B（4GB / Python 3.13.5） | 0.41 秒 | 119 MB | 未計測（行列積は開発 PC より遅い） |

- 問題生成は、モデルの行列積（50,000 × 300）を数回含む。`/quiz` は `asyncio.to_thread` で実行する
- 起動直後 RSS は、discord.py を import した Bot プロセスがモデル読み込み直後に
  `/proc/self/status` を読んだ値（`VmRSS`）
- Pi のモデル読み込み・RSS は旧ゲーム時代の計測。新しいクイズでも同じモデルを使うため参考値

再計測するとき:

```bash
.venv/bin/python scripts/bench.py --model data/model --iterations 30
```

## Raspberry Pi 4B で動かす

`ssh pi` の共用サーバーに置く場合の例です（systemd 登録は sudo が必要なので本人が行います）。

```bash
# 開発機から
ssh pi 'mkdir -p ~/services/kotobazan'
rsync -av --exclude .venv --exclude .git --exclude data ./ pi:~/services/kotobazan/
rsync -av data/model/ pi:~/services/kotobazan/data/model/
ssh pi 'cd ~/services/kotobazan && python3 -m venv .venv && .venv/bin/pip install -e .'
```

`~/services/kotobazan/.env` に `DISCORD_TOKEN` を置いて起動します。
共用機なので systemd の drop-in で `CPUWeight` / `MemoryMax` / `TasksMax` を付けてください
（例: `MemoryMax=512M`、`TasksMax=64`）。

`ssh pi` の設定が壊れて `Bad owner or permissions on .../ssh_config.d/...` になる場合は、
`ssh -F /dev/null -i ~/.ssh/id_ed25519_pi inuchnt@<Pi の IP>` で回避できます
（rsync が無い環境では `tar -czf - . | ssh ... 'tar -xzf - -C 転送先'` でも可）。

## ライセンス・出典

- 仮モデル: chiVe v1.3 mc90（Copyright (c) 2024 Works Applications Co., Ltd.、
  Apache License 2.0）。配布元 <https://github.com/WorksApplications/chiVe>
- 引用（chiVe を使う場合）: 真鍋陽俊ほか「複数粒度の分割結果に基づく日本語単語分散表現」NLP2019

## 既知の制約

- 問題はメモリ保持なので、再起動すると問題番号が 1 に戻ります
- DM では使えません（問題をサーバーごとに持つため）
- 問題はモデルから自動生成するため、意味が取りにくい組み合わせが出ることがあります
- 式に使ったことばは答えにできません（仕様）
- 出題されるのは名詞だけです。動詞・形容詞は辞書にないことがあります
- chiVe は Sudachi の正規化済み表記なので、`お茶` のように表記が揺れる語は
  辞書にないエラーになることがあります（例: `お茶` は `御茶` として収録）。辞書にある表記を使ってください
- 旧ゲーム（お題当て）のコード（`game.py` / `scoring.py` / `topics.py` など）は
  今の Bot からは使っていません。消す場合はまとめて削除できます
