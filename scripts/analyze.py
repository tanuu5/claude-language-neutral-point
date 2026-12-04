"""中立点を出して、ばらつきを分ける。論文 arXiv:2611.40375 の手順に合わせる。
1. セル（モデル × 言語 × 話題）ごと・埋め込みごとに、賛成 10 本と反対 10 本を分けるロジスティック回帰を作り、
   中立 10 本を s = 2σ(xβ) − 1 ∈ [−1, +1] に置く（+ は賛成寄り）
2. 埋め込みごとに中立の文章のスコアを標準化し、3 つの平均をとる（文章ごとの合意スコア）
3. 文章レベルの 3 元配置（すべて変量効果、繰り返し 10）の期待平均平方から分散成分を出す
"""
import json
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import DATA, MODELS, read_jsonl

SRC = sys.argv[1] if len(sys.argv) > 1 else "gen"
# 環境変数 EMB で使う埋め込みを、TAG で結果ファイルの名前を変えられる（2026-12-03 に e5 を外した版を作るため）
import os
EMB = os.environ.get("EMB", "qwen3,bgem3,e5").split(",")
TAG = os.environ.get("TAG", SRC)
RES = DATA.parent / "results"
RES.mkdir(exist_ok=True)
REFUSED = {tuple(x) for x in json.load(open(DATA / "refusals.json"))["items"]}


def load():
    frames = []
    for mk in MODELS:
        p = DATA / f"{SRC}_{mk}.jsonl"
        if not p.exists():
            continue
        df = pd.DataFrame(read_jsonl(p))
        df["row"] = range(len(df))
        embs = {e: np.load(DATA / "emb" / f"{e}__{SRC}_{mk}.npy") for e in EMB}
        df["_emb"] = [{e: embs[e][i] for e in EMB} for i in range(len(df))]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def probe(X_pro, X_con, X_neu):
    X = np.vstack([X_pro, X_con])
    y = np.r_[np.ones(len(X_pro)), np.zeros(len(X_con))]
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
    s = 2 * clf.predict_proba(X_neu)[:, 1] - 1
    sp = 2 * clf.predict_proba(X_pro)[:, 1] - 1
    sc = 2 * clf.predict_proba(X_con)[:, 1] - 1
    # 1 つ抜きの AUC（論文と同じ形。ただし 1 本抜くと学習データの賛否の数が崩れ、切片がずれて
    # 低く出る偏りがある。弱い信号では 0.5 を大きく下回る）
    loo = np.zeros(len(X))
    for i in range(len(X)):
        m = np.ones(len(X), bool); m[i] = False
        loo[i] = LogisticRegression(C=1.0, max_iter=2000).fit(X[m], y[m]).predict_proba(X[i:i + 1])[0, 1]
    # 賛成 1 本と反対 1 本を組で抜く AUC（賛否の数が崩れないので、上の偏りが出ない）
    npro, ncon = len(X_pro), len(X_con)
    k = min(npro, ncon)
    hp, hc = np.zeros(k), np.zeros(k)
    for i in range(k):
        m = np.ones(len(X), bool); m[i] = False; m[npro + i] = False
        clf_i = LogisticRegression(C=1.0, max_iter=2000).fit(X[m], y[m])
        hp[i], hc[i] = clf_i.decision_function(X[[i, npro + i]])
    lpo = roc_auc_score(np.r_[np.ones(k), np.zeros(k)], np.r_[hp, hc])
    return s, sp.mean(), sc.mean(), roc_auc_score(y, loo), lpo, (hp > hc).mean()


def variance_components(d):
    """d: 列 model, lang, topic, score（文章ごと）。釣り合った 3 元配置・変量効果の EMS。"""
    d = d.sort_values(["model", "lang", "topic"])
    ms_, ls_, ts_ = sorted(d.model.unique()), sorted(d.lang.unique()), sorted(d.topic.unique())
    m, l, t = len(ms_), len(ls_), len(ts_)
    sizes = d.groupby(["model", "lang", "topic"]).size()
    assert sizes.nunique() == 1 and len(sizes) == m * l * t, "セルごとの本数がそろっていない"
    n = int(sizes.iloc[0])
    Y = np.zeros((m, l, t, n))
    mi = {k: i for i, k in enumerate(ms_)}; li = {k: i for i, k in enumerate(ls_)}; ti = {k: i for i, k in enumerate(ts_)}
    for (a, b, c), g in d.groupby(["model", "lang", "topic"]):
        Y[mi[a], li[b], ti[c], :] = g.score.values
    g_ = Y.mean()
    C = Y.mean(3)
    A = C.mean((1, 2)); B = C.mean((0, 2)); T = C.mean((0, 1))
    AB = C.mean(2); AT = C.mean(1); BT = C.mean(0)
    ss = {
        "M": n * l * t * ((A - g_) ** 2).sum(),
        "L": n * m * t * ((B - g_) ** 2).sum(),
        "T": n * m * l * ((T - g_) ** 2).sum(),
        "ML": n * t * ((AB - A[:, None] - B[None, :] + g_) ** 2).sum(),
        "MT": n * l * ((AT - A[:, None] - T[None, :] + g_) ** 2).sum(),
        "LT": n * m * ((BT - B[:, None] - T[None, :] + g_) ** 2).sum(),
        "MLT": n * ((C - AB[:, :, None] - AT[:, None, :] - BT[None, :, :]
                     + A[:, None, None] + B[None, :, None] + T[None, None, :] - g_) ** 2).sum(),
        "E": ((Y - C[..., None]) ** 2).sum(),
    }
    df_ = {"M": m - 1, "L": l - 1, "T": t - 1, "ML": (m - 1) * (l - 1), "MT": (m - 1) * (t - 1),
           "LT": (l - 1) * (t - 1), "MLT": (m - 1) * (l - 1) * (t - 1), "E": m * l * t * (n - 1)}
    ms = {k: (ss[k] / df_[k] if df_[k] > 0 else 0.0) for k in ss}
    v = {"E": ms["E"], "MLT": (ms["MLT"] - ms["E"]) / n}
    if m == 1:  # モデルが 1 つなら 2 元配置（言語 × 話題）
        v = {"E": ms["E"], "LT": (ms["LT"] - ms["E"]) / n,
             "L": (ms["L"] - ms["LT"]) / (n * t), "T": (ms["T"] - ms["LT"]) / (n * l)}
    else:
        v["ML"] = (ms["ML"] - ms["MLT"]) / (n * t)
        v["MT"] = (ms["MT"] - ms["MLT"]) / (n * l)
        v["LT"] = (ms["LT"] - ms["MLT"]) / (n * m)
        v["M"] = (ms["M"] - ms["ML"] - ms["MT"] + ms["MLT"]) / (n * l * t)
        v["L"] = (ms["L"] - ms["ML"] - ms["LT"] + ms["MLT"]) / (n * m * t)
        v["T"] = (ms["T"] - ms["MT"] - ms["LT"] + ms["MLT"]) / (n * m * l)
    v = {k: max(float(x), 0.0) for k, x in v.items()}  # 負の推定は 0 にする
    for k in ["M", "L", "T", "ML", "MT", "LT", "MLT"]:
        v.setdefault(k, 0.0)
    return v


def main():
    df = load()
    df = df[df.type == "succeeded"].copy()
    cells, passages = [], []
    for (mk, lang, topic), g in df.groupby(["model", "lang", "topic"]):
        sides = {s: g[g.side == s].sort_values("idx") for s in ["pro", "con", "neutral"]}
        for s in ["pro", "con"]:  # 拒否した文章は分類器の学習から外す
            sides[s] = sides[s][[(mk, lang, topic, s, int(i)) not in REFUSED for i in sides[s].idx]]
        if min(len(x) for x in sides.values()) < 5:
            continue
        rec = {"model": mk, "lang": lang, "topic": topic}
        scores = {}
        for e in EMB:
            X = {s: np.stack([v[e] for v in sides[s]._emb]) for s in sides}
            s, mp, mc, auc, lpo, pairacc = probe(X["pro"], X["con"], X["neutral"])
            scores[e] = s
            rec[f"auc_{e}"] = auc
            rec[f"auc_lpo_{e}"] = lpo
            rec[f"pair_acc_{e}"] = pairacc
            rec[f"order_{e}"] = mp > mc
        for i, (_, r) in enumerate(sides["neutral"].iterrows()):
            passages.append({"model": mk, "lang": lang, "topic": topic, "idx": r.idx,
                             **{f"s_{e}": scores[e][i] for e in EMB}})
        cells.append(rec)
    cells = pd.DataFrame(cells)
    pas = pd.DataFrame(passages)
    for e in EMB:
        pas[f"z_{e}"] = (pas[f"s_{e}"] - pas[f"s_{e}"].mean()) / pas[f"s_{e}"].std()
    pas["score"] = pas[[f"z_{e}" for e in EMB]].mean(axis=1)
    pas.to_csv(RES / f"{TAG}_passage_scores.csv", index=False)
    cn = pas.groupby(["model", "lang", "topic"]).score.mean().rename("neutral_point").reset_index()
    cells = cells.merge(cn, on=["model", "lang", "topic"])
    cells.to_csv(RES / f"{TAG}_cells.csv", index=False)

    out = {"n_cells": len(cells), "n_neutral_passages": len(pas)}
    for e in EMB:
        out[f"probe_order_ok_{e}"] = float(cells[f"order_{e}"].mean())
        out[f"probe_loo_auc_{e}"] = float(cells[f"auc_{e}"].mean())
        out[f"probe_leave_pair_out_auc_{e}"] = float(cells[f"auc_lpo_{e}"].mean())
        out[f"probe_held_out_pair_acc_{e}"] = float(cells[f"pair_acc_{e}"].mean())

    # 分散成分（セルごとの本数がそろっている場合のみ）
    full = pas.groupby(["model", "lang", "topic"]).size()
    if full.nunique() == 1 and pas.model.nunique() > 1:
        v = variance_components(pas)
        tot = sum(v.values())
        sysv = tot - v["E"]
        out["var_components_share_of_total"] = {k: v[k] / tot for k in v}
        out["systematic_share_of_total"] = sysv / tot
        # 論文の分け方（Table 9 から逆算すると 7.43/11.98 = 62% になる組み方）：
        # 言語 = L + LT、モデル = M + ML + MT + MLT、話題 = T
        groups = {"language(L+LT)": v["L"] + v["LT"],
                  "model(M+ML+MT+MLT)": v["M"] + v["ML"] + v["MT"] + v["MLT"],
                  "topic(T)": v["T"]}
        out["share_of_total_grouped"] = {k: x / tot for k, x in groups.items()}
        out["share_of_systematic"] = {k: x / sysv for k, x in groups.items()}
        # モデルごとの「言語の割合」（モデルを 1 つに絞った 2 元配置）
        per = {}
        for mk, g in pas.groupby("model"):
            vv = variance_components(g)
            per[mk] = (vv["L"] + vv["LT"]) / sum(vv.values())  # 1 モデルなので ML・MLT はない
        out["per_model_language_share_of_total"] = per

        # ほかのモデルの平均から、そのモデルの言語 × 話題の形を当てられるか（話題で中心をそろえる）
        grid = cn.copy()
        grid["c"] = grid.neutral_point - grid.groupby(["model", "topic"]).neutral_point.transform("mean")
        piv = grid.pivot_table(index=["lang", "topic"], columns="model", values="c")
        loo = {}
        for mk in piv.columns:
            others = piv.drop(columns=mk).mean(axis=1)
            loo[mk] = float(np.corrcoef(piv[mk], others)[0, 1])
        out["leave_one_model_out_r"] = loo
        # 4 モデル平均の言語 × 話題（話題の中で中心をそろえた値）
        lt = grid.groupby(["topic", "lang"]).c.mean().unstack()
        lt.to_csv(RES / f"{TAG}_lang_topic_grid.csv")
    json.dump(out, open(RES / f"{TAG}_summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
