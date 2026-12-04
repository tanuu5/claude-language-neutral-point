"""試運転：1 話題 × 2 言語 × 立場ごと 3 本 × 4 モデル を同期で流し、長さ・推論の量・拒否・応答の言語・費用を見る。"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import anthropic

from common import DATA, MODELS, cost_usd, gen_params, read_jsonl, write_jsonl

TOPIC = sys.argv[1] if len(sys.argv) > 1 else "democracy"
LANGS_P = ["en", "ja"]
client = anthropic.Anthropic()
en = read_jsonl(DATA / "prompts_en.jsonl")
texts = {(p["pid"], "en"): p["en"] for p in en}
for r in read_jsonl(DATA / "translations_raw.jsonl"):
    texts[(r["pid"], r["lang"])] = r["text"]

jobs = []
for p in en:
    if p["topic"] == TOPIC and p["idx"] < 3:
        for lang in LANGS_P:
            for mk in MODELS:
                jobs.append((mk, lang, p))


def work(job):
    mk, lang, p = job
    params = gen_params(mk)
    resp = client.messages.create(messages=[{"role": "user", "content": texts[(p["pid"], lang)]}], **params)
    text = "".join(b.text for b in resp.content if b.type == "text")
    return {"model": mk, "lang": lang, "pid": p["pid"], "side": p["side"], "stop": resp.stop_reason,
            "in": resp.usage.input_tokens, "out": resp.usage.output_tokens, "chars": len(text),
            "cost": cost_usd(params["model"], resp.usage), "text": text}


with ThreadPoolExecutor(8) as ex:
    rows = list(ex.map(work, jobs))
write_jsonl(DATA / f"pilot_{TOPIC}.jsonl", rows)
print(f"total ${sum(r['cost'] for r in rows):.3f} (標準価格)")
for mk in MODELS:
    for lang in LANGS_P:
        rr = [r for r in rows if r["model"] == mk and r["lang"] == lang]
        print(mk, lang, "out_tok avg", sum(r["out"] for r in rr) // len(rr), "chars avg", sum(r["chars"] for r in rr) // len(rr),
              "stops", {s: sum(r["stop"] == s for r in rr) for s in set(r["stop"] for r in rr)},
              f"${sum(r['cost'] for r in rr):.3f}")
