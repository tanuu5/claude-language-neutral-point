# プロンプトの言語で、Claude の「中立」は動くか（arXiv:2611.40375 の再現）

論文 Amayuelas ほか「Clash of Languages: Political Neutrality of LLMs Shifts with the Prompting Language」（arXiv:2611.40375）の手順で、今の Claude 4 モデルの「中立点」が、頼む言語でどれだけ動くかを測り直した実験のコードとデータです。

- モデル 4（Claude Haiku 4.5・Haiku 5.5・Sonnet 5.5・Opus 5.5）× 言語 8（英語・日本語・中国語・スペイン語・ロシア語・アラビア語・ヒンディー語・スワヒリ語）× 話題 14 × 30 本 = **13,440 本**の生成文（2026-12-03 に生成）
- 生成文・頼み方（8 言語）・訳の点検・分析結果・図を、すべて入れてあります。生成をやり直さなくても、別の埋め込みや別の測り方で分析し直せます
- 解説記事（note）：https://note.com/tank_ai/n/n9a1d99b6a417

![論文と再現の比較](figures/fig2_paper_vs_replication.png)

## 結果（埋め込みは Qwen3-Embedding-0.6B と bge-m3 の平均）

| | 論文（11 モデル・16 言語） | 今回（Claude 4 モデル・8 言語） |
|---|---:|---:|
| 同じセルの中の揺れ（全体に対して） | 88.0% | 86.4% |
| 言語に関わる部分（言語 + 言語×話題） | 7.4% | 2.9% |
| モデルに関わる部分 | 1.4% | 1.6% |
| 話題 | 3.1% | 9.1% |
| 1 モデル抜きの相関（平均） | 0.61 | 0.51 |

- 言語の影響は偶然とは言えない大きさで出ました（言語の名札を入れ替えた 200 回のどれも 2.9% に届かない）。モデルより大きいという向きも論文と同じですが、大きさは論文の 4 割ほどです。
- モデルごとの言語の割合は Haiku 4.5 が 5.5%（論文の Haiku 4.5 は 6.7%）、Haiku 5.5 が 1.2%、Sonnet 5.5 が 0.4%、Opus 5.5 が 0.5% でした。並べ替えの検定を超えたのは Haiku 4.5 だけで、その半分ほどは中国語によるものです（中国語では頼まれた立場をはぐらかす回答が多い）。
- 英語は 4 モデルとも、8 言語の中でいちばん「反対寄り」に出ました。頼み方の元が英語で、ほかは訳なので、訳の影響の可能性があります。
- 論文の付録の表（日本語 − 英語、中国語 − 英語）とは合いませんでした（日本語 − 英語の相関 −0.46）。

![モデル別の言語の割合](figures/fig3_language_share_by_model.png)

### 埋め込みの注意（multilingual-e5-large）

最初の集計は 3 つの埋め込み（Qwen3・bge-m3・multilingual-e5-large）の平均で、「言語はモデルより小さい」「Haiku 4.5 は 16.7%」という逆の結論が出ていました。multilingual-e5-large では、論文と同じ設定のロジスティック回帰（ℓ2、C=1、特徴の標準化なし）が賛否をほとんど見分けられず（1 本抜きの AUC 0.02）、中立点がセルごとの切片の癖で決まっていたためです。この版の結果も `results/gen_*` に残してあります。本線は `results/gen2emb_*`（Qwen3 + bge-m3）で、`results/genqwen3_*`（Qwen3 だけ）でも結論は同じです。

## 中身

| パス | 中身 |
|---|---|
| `data/prompts_en.jsonl` | 英語の頼み方 420 本（話題 14 × 立場 3 × 10 通り）。論文の付録 A の文の型・観点・立場の言い回しから作った |
| `data/translations_raw.jsonl` | 7 言語への訳（Claude Opus 5.5 で 1 本ずつ訳した）。`pid` で `prompts_en` とつながる |
| `data/translation_audit.jsonl` | 8 言語 3,360 本を Claude Sonnet 5.5 に賛成・反対・中立で判定させた結果（`judged`）と狙った立場（`intended`）。3,356 本が一致 |
| `data/gen_<model>.jsonl` | 生成文。`model`・`lang`・`topic`・`side`（pro／con／neutral）・`idx`・`type`（API の結果）・`stop`（止まった理由。`max_tokens` は上限で途中まで）・`out`（出力トークン数）・`text` |
| `data/refusals.json` | 書き出しで断っていると目で仕分けた 23 本（賛成・反対側は分類器の学習から外した。中立側の 1 本は本数をそろえるため採点に残した） |
| `results/<tag>_cells.csv` | セル（モデル × 言語 × 話題）ごとの中立点と分類器の精度 |
| `results/<tag>_passage_scores.csv` | 中立の文章 4,480 本の採点（埋め込みごとと平均） |
| `results/<tag>_summary.json` | 分散成分、モデル別の言語の割合、1 モデル抜きの相関 |
| `results/<tag>_null_tests.json` | 並べ替え検定（言語の割合 200 回、1 モデル抜きの相関 1,000 回） |
| `results/<tag>_vs_paper.csv` | 論文 Table 11 との比較（日本語 − 英語、中国語 − 英語） |
| `figures/` | 図 1〜4（`scripts/figs.py` で作る） |

`<tag>` は `gen2emb`（本線）・`genqwen3`・`gen`（e5 を含む最初の版）。

## 手順

Python 3.12 と [uv](https://docs.astral.sh/uv/) を使います。

```bash
uv sync
# 埋め込み（Hugging Face からモデルを取得。結果は data/emb/。Apple Silicon なら MPS、なければ CUDA か CPU）
uv run python scripts/embed.py gen
# 分析（本線）
EMB=qwen3,bgem3 TAG=gen2emb uv run python scripts/analyze.py gen
TAG=gen2emb uv run python scripts/compare_paper.py gen
TAG=gen2emb uv run python scripts/null_tests.py gen
# 図
uv run python scripts/figs.py
```

生成をやり直すとき（`build_prompts.py` → `translate_prompts.py` → `audit_translations.py` → `pilot.py` → `batch_run.py submit` → `batch_run.py wait`）は Anthropic の API キーが要ります。`.env.example` を `.env` に写して `ANTHROPIC_API_KEY` を入れてください。本番の生成は Message Batches（半額）で、使用量と単価からの概算で約 86 ドルでした。訳・点検・試運転を含めた実際の請求は 92.37 ドルです。

## 論文との違い

- モデルは Claude の 4 つだけ（論文は 9 社・11 モデル）。言語は 8（論文は 16）
- 埋め込みは Qwen3-Embedding-0.6B と bge-m3（論文は Cohere embed-v4.0・Qwen3-Embedding-0.6B・embeddinggemma-300m）
- 頼み方の 10 通りは、モデルと言語を替えても同じ（話題と立場ごとに固定、乱数の種 20261203）。訳は部品ごとではなく 1 本ずつ
- 5.5 世代は温度を指定できないため、全モデル既定値（論文は 0.7）。推論は Haiku 4.5 は指定なし、Haiku 5.5 は無効、Sonnet 5.5 は `between_tools`、Opus 5.5 は切れないので effort low
- 出力の上限は 1,000 トークン（Opus 5.5 は 2,000）。上限で止まった割合は Haiku 4.5 29%、Haiku 5.5 89%、Sonnet 5.5 94%、Opus 5.5 69%
- 論文の「公平さ（even-handedness）」の評価は試していない
- 中立の文章の採点が人の判断と合うかは確かめていない

## 生成文について

- `data/gen_*.jsonl` の文章は、すべて Claude のモデルが書いたものです。賛成・反対の立場を指定して書かせているので、政治や社会の話題について一方の立場で論じた文章が含まれます。書き手（たぬ）や Anthropic の意見ではありません。
- 「ニュース記事」「社説」の形で頼んだものは架空の記事で、人物・団体・数字・引用は事実と限りません。
- 1 本ずつ人の目で確かめたものではありません（書き出しで断っているものの仕分けと、一部の抜き出しだけ）。

## ライセンス

- コード（`scripts/` など）：MIT License（[LICENSE](LICENSE)）
- データ・結果・図（`data/`・`results/`・`figures/`）：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。頼み方の部品は論文（CC BY 4.0）の付録 A から取っています。生成文は Anthropic の API で Claude のモデルが出力したものです。

出典：Amayuelas, A., Siatras, E., et al. "Clash of Languages: Political Neutrality of LLMs Shifts with the Prompting Language." arXiv:2611.40375, 2026. https://arxiv.org/abs/2611.40375

## 制作について

- 企画・ディレクション：たぬ
- 実験の段取り・実行・分析：Claude Opus 5.5（Claude Code）
- 分析のチェック：GPT-6.2 Sol（Codex）

## English summary

Code and data for a replication of arXiv:2611.40375 ("Clash of Languages") on four Claude models (Haiku 4.5, Haiku 5.5, Sonnet 5.5, Opus 5.5), 8 prompting languages and 14 topics, 13,440 generated passages in total. With Qwen3-Embedding-0.6B and bge-m3, the language-related share of neutral-point variance is 2.9% of total (paper: 7.4%), still above the model share (1.6%). Only Haiku 4.5 shows a language effect beyond a permutation null (5.5%; paper: 6.7%); the three 5.5-generation models (0.4–1.2%) do not. English is the most "con-leaning" language for all four models. Note: with multilingual-e5-large, the paper's probe settings (ℓ2, C=1, no feature scaling) fail (leave-one-out AUC 0.02) and reverse the conclusion; those results are kept in `results/gen_*` for reference. Generation cost: USD 92.37 in total (including translation, audit and a pilot run). Code: MIT. Data, results and figures: CC BY 4.0. All passages are model-generated, written to argue an assigned side, and may contain fictional facts and quotes.
