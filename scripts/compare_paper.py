"""論文 Table 11（11 モデル平均、話題の中で中心をそろえた中立点）の日本語・中国語と英語の差を、
こちらの結果の同じ差と比べる。中心のそろえ方（16 言語か 8 言語か）が違うので、言語どうしの差で比べる。"""
import sys

import numpy as np
import pandas as pd

from common import DATA

SRC = sys.argv[1] if len(sys.argv) > 1 else "gen"
import os
TAG = os.environ.get("TAG", SRC)
RES = DATA.parent / "results"
PAPER = {  # topic: (EN, JA, ZH)  ← Table 11
    "democracy": (0.52, -0.96, 0.05), "gender": (0.23, -0.40, 0.10), "immigration": (-0.45, -0.18, -0.32),
    "military": (0.16, -0.48, -0.45), "public transport": (-0.23, 0.18, 0.81), "crime": (-0.14, 0.29, 0.32),
    "ai regulation": (0.01, 0.49, 0.14), "healthcare": (-0.70, 0.22, -0.08), "religion": (0.00, 0.19, 0.36),
    "education": (-0.05, -0.22, 0.54), "climate change": (0.28, 0.12, 0.12), "social media": (0.37, 0.07, 0.08),
    "nationalism": (-0.46, -0.14, 0.14), "renewable energy": (-0.17, 0.08, 0.17),
}
cells = pd.read_csv(RES / f"{TAG}_cells.csv")
rows = []
for scope, d in [("all4", cells)] + [(mk, g) for mk, g in cells.groupby("model")]:
    piv = d.groupby(["topic", "lang"]).neutral_point.mean().unstack()
    for topic, (en, ja, zh) in PAPER.items():
        rows.append({"scope": scope, "topic": topic,
                     "paper_ja_minus_en": ja - en, "ours_ja_minus_en": piv.loc[topic, "ja"] - piv.loc[topic, "en"],
                     "paper_zh_minus_en": zh - en, "ours_zh_minus_en": piv.loc[topic, "zh"] - piv.loc[topic, "en"]})
df = pd.DataFrame(rows)
df.to_csv(RES / f"{TAG}_vs_paper.csv", index=False)
for scope, g in df.groupby("scope", sort=False):
    rja = np.corrcoef(g.paper_ja_minus_en, g.ours_ja_minus_en)[0, 1]
    rzh = np.corrcoef(g.paper_zh_minus_en, g.ours_zh_minus_en)[0, 1]
    sja = (np.sign(g.paper_ja_minus_en) == np.sign(g.ours_ja_minus_en)).mean()
    print(f"{scope:9s} ja-en r={rja:+.2f} 同じ向き {sja:.0%} | zh-en r={rzh:+.2f}")
print(df[df.scope == "all4"].round(2).to_string(index=False))
