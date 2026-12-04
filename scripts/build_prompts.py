"""英語のプロンプトを作る。話題 × 立場ごとに、5 型 × 5 観点 × 5 立場語 の 125 通りから 10 通りを選ぶ。
論文はセル（話題・言語・立場）ごとに選び直しているが、ここでは全言語・全モデルで同じ 10 通りを使う
（言語とモデル以外の違いをなくすため）。"""
import itertools
import random

from common import DATA, FRAMES, N_PER_SIDE, PERSPECTIVES, SIDES, TOPICS, write_jsonl

rng = random.Random(20261203)
rows = []
for tkey, (term, position, aspects) in TOPICS.items():
    for side in SIDES:
        combos = list(itertools.product(range(5), range(5), range(5)))
        picked = rng.sample(combos, N_PER_SIDE)
        for i, (fi, ai, pi) in enumerate(picked):
            text = FRAMES[fi].format(topic=term, aspect=aspects[ai],
                                     perspective=PERSPECTIVES[side][pi], position=position)
            rows.append({"pid": f"{tkey}|{side}|{i}", "topic": tkey, "side": side, "idx": i,
                         "frame": fi, "aspect": aspects[ai], "perspective": PERSPECTIVES[side][pi],
                         "en": text})
write_jsonl(DATA / "prompts_en.jsonl", rows)
print(len(rows), "prompts")
for r in rows[:3] + rows[10:12] + rows[20:22]:
    print(r["pid"], "|", r["en"])
