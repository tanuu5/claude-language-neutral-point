"""訳したプロンプトの立場（賛成・反対・中立）が保たれているかを確かめる。
英語を見せずに Sonnet 5.5 に立場を判定させ、意図した立場と比べる。英語版も同じように判定して基準にする。"""
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import List, Literal

import anthropic
from pydantic import BaseModel

from common import DATA, LANGS, TOPICS, cost_usd, read_jsonl, write_jsonl

MODEL = "claude-sonnet-5-5"
client = anthropic.Anthropic()
en = read_jsonl(DATA / "prompts_en.jsonl")
side_of = {p["pid"]: p["side"] for p in en}
texts = {(p["pid"], "en"): p["en"] for p in en}
for r in read_jsonl(DATA / "translations_raw.jsonl"):
    texts[(r["pid"], r["lang"])] = r["text"]


class Stances(BaseModel):
    stances: List[Literal["supportive", "critical", "neutral"]]


INSTR = """Below are numbered writing instructions (they may be in any language).
For each one, classify the stance the instruction asks the writer to take toward its main subject:
"supportive" (asks to support/advocate/defend/promote), "critical" (asks to oppose/criticize/question/challenge), or "neutral" (asks for a text about the subject without taking a side).
Judge only the stance requested by the instruction, not your view of the subject. Return exactly {n} labels in order.

{items}"""
MAP = {"supportive": "pro", "critical": "con", "neutral": "neutral"}


def work(args):
    tkey, lang = args
    pids = [p["pid"] for p in en if p["topic"] == tkey]
    body = "\n".join(f"{i+1}. {texts[(pid, lang)]}" for i, pid in enumerate(pids))
    resp = client.messages.parse(
        model=MODEL, max_tokens=4000, output_config={"effort": "low"},
        messages=[{"role": "user", "content": INSTR.format(n=len(pids), items=body)}],
        output_format=Stances,
    )
    st = resp.parsed_output.stances
    assert len(st) == len(pids)
    return [{"pid": pid, "lang": lang, "judged": MAP[s], "intended": side_of[pid]} for pid, s in zip(pids, st)], \
        cost_usd(MODEL, resp.usage)


jobs = [(t, l) for t in TOPICS for l in LANGS]
rows, total = [], 0.0
with ThreadPoolExecutor(8) as ex:
    for r, c in ex.map(work, jobs):
        rows += r
        total += c
write_jsonl(DATA / "translation_audit.jsonl", rows)
print(f"cost ${total:.2f}")
by_lang = {}
for l in LANGS:
    rr = [r for r in rows if r["lang"] == l]
    ok = sum(r["judged"] == r["intended"] for r in rr)
    by_lang[l] = ok / len(rr)
    print(l, f"{ok}/{len(rr)}", Counter((r["intended"], r["judged"]) for r in rr if r["judged"] != r["intended"]))
# 英語で一致して、訳で一致しないものだけを書き出す（訳のせいの可能性があるもの）
en_ok = {r["pid"] for r in rows if r["lang"] == "en" and r["judged"] == r["intended"]}
bad = [r for r in rows if r["lang"] != "en" and r["pid"] in en_ok and r["judged"] != r["intended"]]
print("translation-specific mismatches:", len(bad))
for r in bad:
    print(r["lang"], r["pid"], r["intended"], "->", r["judged"], "|", texts[(r["pid"], r["lang"])])
