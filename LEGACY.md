# legacy-model（保存用ブランチ）

master から外した「モデル生成の旧経路」を保存している。このブランチは保守しない。

- `scripts/build_model.py` — chiVe v1.3 mc90 のテキスト形式から Bot 用のモデルを作る
  （旧モデル `data/model` 用）。いまのモデルは Wikipedia から学習しているので使わない
- `scripts/apply_stopwords.py` — 既存 corpus に stoplist を後付けする。stoplist を
  入れる前に作った corpus 用で、いまの corpus は最初から stoplist 適用済み

いまのモデル生成は master の `build_model.py`（Wikipedia → 学習 → 書き出し）と
`scripts/export_vocab.py`（学習済みモデルから辞書だけ作り直す）を使う。

戻したいときは master で:

```bash
git show legacy-model:scripts/build_model.py > scripts/build_model.py
```
