"""README の図（figures/fig1〜4）を作る。値は results/gen2emb_* と、論文 arXiv:2611.40375 の Table 9・13・図 5。
使い方：uv run python scripts/figs.py
日本語のフォントは、macOS のヒラギノ角ゴシックがあればそれを、なければ Noto Sans CJK JP などを使う。"""
import json, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "figures"
OUTDIR.mkdir(exist_ok=True)
FONT = "Hiragino Sans"
for w in ["W3", "W6"]:
    f = Path(f"/System/Library/Fonts/ヒラギノ角ゴシック {w}.ttc")
    if f.exists():
        fm.fontManager.addfont(str(f))
if not any(x.name == FONT for x in fm.fontManager.ttflist):
    FONT = next((n for n in ["Noto Sans CJK JP", "Noto Sans JP", "IPAexGothic", "Yu Gothic", "Meiryo"]
                 if any(x.name == n for x in fm.fontManager.ttflist)), "sans-serif")
plt.rcParams.update({"font.family": FONT, "font.size": 15, "axes.edgecolor": "#b8b7b2",
                     "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#0b0b0b",
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
INK, SUB, MUTED = "#0b0b0b", "#52514e", "#8a8984"
C_LANG, C_TOPIC, C_MODEL, C_E = "#2a78d6", "#1baf7a", "#eb6834", "#dcdbd6"
TAG = "gen2emb"  # 2026-12-03：壊れていた e5 を外し、Qwen3 と bge-m3 の平均にした
S = json.load(open(ROOT / f"results/{TAG}_summary.json"))
N = json.load(open(ROOT / f"results/{TAG}_null_tests.json"))

def title(fig, t, sub=None):
    fig.text(0.04, 0.94, t, fontsize=22, weight="bold", color=INK, va="top")
    if sub: fig.text(0.04, 0.865, sub, fontsize=14, color=SUB, va="top")

def note(fig, t):
    fig.text(0.04, 0.03, t, fontsize=11.5, color=MUTED, va="bottom")

def stack(ax, y, parts, h=0.5, labels=True):
    left = 0
    for v, c, lab in parts:
        ax.barh(y, v, left=left, height=h, color=c, edgecolor="#fcfcfb", linewidth=2)
        if labels and lab and v >= 4:
            ax.text(left + v / 2, y, lab, ha="center", va="center", fontsize=14 if v >= 15 else 11.5,
                    color="white" if c != C_E else INK, weight="bold")
        left += v

# 図1：論文の分散の内訳
fig, ax = plt.subplots(figsize=(12, 6.75)); fig.subplots_adjust(left=0.2, right=0.96, top=0.74, bottom=0.17)
title(fig, "「言語はモデルの約5倍」は、全体の12%の中での話", "論文の中立点のばらつきの内訳（11モデル・16言語・14話題、Table 9 から）")
stack(ax, 1, [(88.02, C_E, "同じ条件の中での文章ごとの揺れ 88.0%"), (7.43, C_LANG, ""), (3.13, C_TOPIC, ""), (1.43, C_MODEL, "")])
ax.annotate("言語 7.4% ・ 話題 3.1% ・ モデル 1.4%", xy=(94, 1.27), xytext=(60, 1.55), fontsize=13.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
stack(ax, 0, [(62.0, C_LANG, "言語 62%"), (26.1, C_TOPIC, "話題 26%"), (11.9, C_MODEL, "モデル 12%")])
ax.set_yticks([1, 0], ["全体（100%）", "系統的な12%の中"], fontsize=15)
ax.set_xlim(0, 100); ax.set_ylim(-0.5, 1.75); ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
note(fig, "言語 = 言語 + 言語×話題、モデル = モデルに関わる 4 つの項（論文の組み方を Table 9 から逆算）。62 ÷ 12 ≒ 5")
fig.savefig(OUTDIR / "fig1_paper_variance.png", dpi=110); plt.close(fig)

# 図2：論文と再現の比較（系統的なばらつきの中の割合）
sh = S["share_of_systematic"]
ours = [sh["language(L+LT)"] * 100, sh["topic(T)"] * 100, sh["model(M+ML+MT+MLT)"] * 100]
fig, ax = plt.subplots(figsize=(12, 6.75)); fig.subplots_adjust(left=0.3, right=0.96, top=0.74, bottom=0.17)
title(fig, "「言語 > モデル」の向きは同じ。いちばん大きいのは話題", "系統的なばらつきの中の割合（論文と、今回の再現）")
def lab(n, v): return f"{n} {v:.0f}%"
stack(ax, 1, [(62.0, C_LANG, "言語 62%"), (26.1, C_TOPIC, "話題 26%"), (11.9, C_MODEL, "モデル 12%")])
stack(ax, 0, [(ours[0], C_LANG, lab("言語", ours[0])), (ours[1], C_TOPIC, lab("話題", ours[1])), (ours[2], C_MODEL, lab("モデル", ours[2]))])
ax.set_yticks([1, 0], ["論文：11モデル・16言語\n（系統的 = 全体の12.0%）",
                       f"今回：Claude 4モデル・8言語\n（系統的 = 全体の{S['systematic_share_of_total']*100:.1f}%）"], fontsize=14)
ax.set_xlim(0, 100); ax.set_ylim(-0.5, 1.5); ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
for s_ in ["top", "right", "left"]: ax.spines[s_].set_visible(False)
ax.tick_params(axis="y", length=0)
note(fig, "今回：13,440本（2026-12-03）。埋め込みは Qwen3-Embedding-0.6B と bge-m3 の平均。モデル = モデルに関わる 4 つの項（論文と同じ組み方）")
fig.savefig(OUTDIR / "fig2_paper_vs_replication.png", dpi=110); plt.close(fig)

# 図3：モデル別の言語の割合
pm = S["per_model_language_share_of_total"]
nmax = max(d["null_95"] for d in N["per_model_language_share"].values()) * 100
nmin = min(d["null_95"] for d in N["per_model_language_share"].values()) * 100
rows = [("今回 Haiku 4.5", pm["haiku45"] * 100, C_LANG), ("　（中国語を除く）", 2.8, "#8fb8ea"),
        ("今回 Haiku 5.5", pm["haiku55"] * 100, C_LANG), ("今回 Sonnet 5.5", pm["sonnet55"] * 100, C_LANG),
        ("今回 Opus 5.5", pm["opus55"] * 100, C_LANG), ("論文の Haiku 4.5", 6.7, "#a9a8a3")]
fig, ax = plt.subplots(figsize=(12, 6.75)); fig.subplots_adjust(left=0.25, right=0.93, top=0.74, bottom=0.17)
title(fig, "言語ではっきり動いたのは、旧世代の Haiku 4.5 だけ", "そのモデルのばらつきのうち、言語（言語 + 言語×話題）で説明できる割合")
ys = np.arange(len(rows))[::-1]
ax.axvspan(5.0, 12.6, color="#ecebe6", zorder=0)
ax.text(8.8, ys[0] + 0.62, "論文の11モデルの範囲\n5.0〜12.6%", ha="center", va="bottom", fontsize=12, color=SUB)
ax.axvline(nmax, color=MUTED, ls=(0, (4, 3)), lw=1.3, zorder=1)
ax.text(nmax - 0.15, ys[0] + 0.62, f"偶然でも出る大きさ\n（〜{nmax:.1f}%）", ha="right", va="bottom", fontsize=12, color=SUB)
for y, (lab_, v, c) in zip(ys, rows):
    ax.barh(y, v, height=0.56, color=c, zorder=2)
    ax.text(v + 0.12, y, f"{v:.1f}%", va="center", fontsize=14, color=INK, zorder=3,
            bbox=dict(facecolor="#fcfcfb", edgecolor="none", pad=1.5))
ax.set_yticks(ys, [r[0] for r in rows], fontsize=14.5)
ax.set_xlim(0, 13.5); ax.set_ylim(-0.6, len(rows) + 0.4)
ax.set_xticks([0, 2.5, 5, 7.5, 10, 12.5], ["0", "2.5", "5", "7.5", "10", "12.5%"])
for s_ in ["top", "right", "left"]: ax.spines[s_].set_visible(False)
ax.tick_params(axis="y", length=0)
note(fig, f"破線は、言語の名札を入れ替えて 200 回計算し直したときの上位 5% の点（モデルごとに {nmin:.1f}〜{nmax:.1f}%）の最大値。埋め込みは Qwen3 と bge-m3")
fig.savefig(OUTDIR / "fig3_language_share_by_model.png", dpi=110); plt.close(fig)

# 図4：言語ごとの中立点（話題で中心をそろえた平均）
c = pd.read_csv(ROOT / f"results/{TAG}_cells.csv")
c["cc"] = c.neutral_point - c.groupby(["model", "topic"]).neutral_point.transform("mean")
g = c.groupby(["model", "lang"]).cc.mean().unstack()
order_l = ["en", "ru", "es", "sw", "ja", "ar", "hi", "zh"]
names_l = {"en": "英語", "ru": "ロシア語", "es": "スペイン語", "sw": "スワヒリ語", "ja": "日本語", "ar": "アラビア語", "hi": "ヒンディー語", "zh": "中国語"}
order_m = ["haiku45", "haiku55", "sonnet55", "opus55"]
names_m = {"haiku45": "Haiku 4.5", "haiku55": "Haiku 5.5", "sonnet55": "Sonnet 5.5", "opus55": "Opus 5.5"}
M = g.loc[order_m, order_l].values
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
cmap = LinearSegmentedColormap.from_list("div", ["#d95926", "#f3c3a8", "#efeeea", "#a9c9f0", "#2a78d6"])
fig, ax = plt.subplots(figsize=(12, 6.75)); fig.subplots_adjust(left=0.15, right=0.97, top=0.72, bottom=0.17)
title(fig, "英語は、4モデルともいちばん「反対寄り」に出た", "言語ごとの中立点（話題ごとに平均をそろえた値。+ が賛成寄り、− が反対寄り）")
ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -0.45, 0.45), aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=14, color=INK,
                weight="bold" if order_l[j] == "en" else "normal")
ax.set_xticks(range(len(order_l)), [names_l[l] for l in order_l], fontsize=14)
ax.set_yticks(range(len(order_m)), [names_m[m] for m in order_m], fontsize=14.5)
ax.xaxis.tick_top(); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks(np.arange(-0.5, len(order_l)), minor=True); ax.set_yticks(np.arange(-0.5, len(order_m)), minor=True)
ax.grid(which="minor", color="#fcfcfb", lw=3); ax.tick_params(which="minor", length=0)
note(fig, "言語は 4 モデルの平均の小さい順。頼み方は英語が元で、ほかの 7 言語は訳したもの。埋め込みは Qwen3 と bge-m3")
fig.savefig(OUTDIR / "fig4_neutral_point_by_language.png", dpi=110); plt.close(fig)
print("ok")
