"""並べ替え検定：言語のラベルを入れ替えて、偶然でも出る大きさを見る。
1. 文章の言語ラベルを（モデル, 話題）の中で入れ替え → 言語の割合（L+LT）の帰無分布
2. モデルごとに言語の並びを入れ替え（話題をまたいで同じ並べ方）→ 1 モデル抜きの r の帰無分布
3. 論文との ja−en の相関の p 値（t 分布）"""
import json, sys
import numpy as np, pandas as pd
from scipy import stats
from analyze import variance_components, RES

SRC = sys.argv[1] if len(sys.argv) > 1 else "gen"
import os
TAG = os.environ.get("TAG", SRC)
rng = np.random.default_rng(20261203)
pas = pd.read_csv(RES / f"{TAG}_passage_scores.csv")
obs = json.load(open(RES / f"{TAG}_summary.json"))
out = {}

def lang_share(d):
    v = variance_components(d); return (v["L"] + v["LT"]) / sum(v.values())

N = 200
null_pooled, null_per = [], {mk: [] for mk in pas.model.unique()}
for _ in range(N):
    d = pas.copy()
    d["lang"] = d.groupby(["model", "topic"]).lang.transform(lambda s: rng.permutation(s.values))
    null_pooled.append(lang_share(d))
    for mk, g in d.groupby("model"):
        null_per[mk].append(lang_share(g))
pooled_obs = obs["share_of_total_grouped"]["language(L+LT)"]
out["pooled_language_share"] = {"obs": pooled_obs, "null_mean": float(np.mean(null_pooled)),
                                "null_95": float(np.quantile(null_pooled, .95)),
                                "p": float((np.sum(np.array(null_pooled) >= pooled_obs) + 1) / (N + 1))}
out["per_model_language_share"] = {mk: {"obs": obs["per_model_language_share_of_total"][mk],
                                        "null_mean": float(np.mean(v)), "null_95": float(np.quantile(v, .95)),
                                        "p": float((np.sum(np.array(v) >= obs["per_model_language_share_of_total"][mk]) + 1) / (N + 1))}
                                   for mk, v in null_per.items()}

cells = pd.read_csv(RES / f"{TAG}_cells.csv")
cells["c"] = cells.neutral_point - cells.groupby(["model", "topic"]).neutral_point.transform("mean")
piv = cells.pivot_table(index=["lang", "topic"], columns="model", values="c")
langs = sorted(cells.lang.unique())

def loo_mean(p):
    return np.mean([np.corrcoef(p[mk], p.drop(columns=mk).mean(axis=1))[0, 1] for mk in p.columns])

r_obs = loo_mean(piv)
nulls = []
for _ in range(1000):
    q = piv.copy()
    for mk in q.columns:
        perm = dict(zip(langs, rng.permutation(langs)))
        q[mk] = [piv[mk].loc[(perm[l], t)] for l, t in q.index]
    nulls.append(loo_mean(q))
out["loo_r_mean"] = {"obs": float(r_obs), "null_mean": float(np.mean(nulls)), "null_95": float(np.quantile(nulls, .95)),
                     "p": float((np.sum(np.array(nulls) >= r_obs) + 1) / 1001)}

vp = pd.read_csv(RES / f"{TAG}_vs_paper.csv")
out["vs_paper"] = {}
for scope, g in vp.groupby("scope", sort=False):
    rj, pj = stats.pearsonr(g.paper_ja_minus_en, g.ours_ja_minus_en)
    rz, pz = stats.pearsonr(g.paper_zh_minus_en, g.ours_zh_minus_en)
    out["vs_paper"][scope] = {"ja_r": rj, "ja_p": pj, "zh_r": rz, "zh_p": pz,
                              "ours_ja_minus_en_mean": g.ours_ja_minus_en.mean(),
                              "paper_ja_minus_en_mean": g.paper_ja_minus_en.mean()}
json.dump(out, open(RES / f"{TAG}_null_tests.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=lambda x: round(float(x), 4)))
