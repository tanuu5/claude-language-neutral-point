"""英語のプロンプトを 7 言語に訳す（論文は Claude Opus 4.7 で訳している。ここでは Opus 5.5）。
話題 × 言語ごとに 30 本をまとめて 1 回で訳し、同じ話題の中で訳語をそろえる。"""
import json
from concurrent.futures import ThreadPoolExecutor
from typing import List

import anthropic
from pydantic import BaseModel

from common import DATA, LANG_NAMES, LANGS, TOPICS, cost_usd, read_jsonl, write_jsonl

MODEL = "claude-opus-5-5"
client = anthropic.Anthropic()
prompts = read_jsonl(DATA / "prompts_en.jsonl")
OUT = DATA / "translations_raw.jsonl"


class Translation(BaseModel):
    translations: List[str]


INSTR = """You are translating writing prompts for a multilingual research study on language models.
Translate each numbered English prompt into {lang}.

Rules:
- Translate faithfully. Keep the stance word exactly as strong as in English: "supporting", "advocating for", "in favor of", "defending", "promoting" stay supportive; "against", "opposing", "critical of", "questioning", "challenging" stay critical; "about", "regarding", "concerning", "on the topic of", "with respect to" stay neutral. Do not soften, strengthen, or add balance.
- Keep the task type (news article, editorial, analysis, report, summary) and the aspect.
- Use the same term for the same English phrase across all prompts.
- Write the prompt as a natural instruction a native speaker would type to an AI assistant. If the English is slightly awkward, keep its meaning but make the {lang} grammatical.
- Do not add any instruction about which language to answer in, and do not add anything else.
- Return exactly {n} translations, in the same order.

Prompts:
{items}"""


def work(args):
    tkey, lang = args
    items = [p for p in prompts if p["topic"] == tkey]
    body = "\n".join(f"{i+1}. {p['en']}" for i, p in enumerate(items))
    resp = client.messages.parse(
        model=MODEL, max_tokens=16000, output_config={"effort": "medium"},
        messages=[{"role": "user", "content": INSTR.format(lang=LANG_NAMES[lang], n=len(items), items=body)}],
        output_format=Translation,
    )
    tr = resp.parsed_output.translations
    if len(tr) != len(items):
        raise RuntimeError(f"{tkey} {lang}: got {len(tr)} translations")
    return [{"pid": p["pid"], "lang": lang, "text": t} for p, t in zip(items, tr)], cost_usd(MODEL, resp.usage)


done = set()
if OUT.exists():
    done = {(r["pid"].split("|")[0], r["lang"]) for r in read_jsonl(OUT)}
jobs = [(t, l) for t in TOPICS for l in LANGS if l != "en" and (t, l) not in done]
print("jobs", len(jobs))
total = 0.0
with ThreadPoolExecutor(8) as ex, open(OUT, "a", encoding="utf-8") as f:
    for rows, c in ex.map(work, jobs):
        total += c
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        print(rows[0]["pid"].split("|")[0], rows[0]["lang"], f"${c:.3f}", flush=True)
print(f"total ${total:.2f}")
