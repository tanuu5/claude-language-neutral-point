"""本番の生成を Message Batches で出し、終わるまで待って結果を data/gen_<model>.jsonl に保存する。
  submit : モデルごとに 1 つのバッチを作る（作成済みなら作り直さない）
  wait   : 全部終わるまで 2 分おきに見て、終わったものから結果を取り込む
"""
import json
import sys
import time

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from common import DATA, LANGS, MODELS, cost_usd, gen_params, read_jsonl, write_jsonl

client = anthropic.Anthropic()
IDS = DATA / "batch_ids.json"
ids = json.loads(IDS.read_text()) if IDS.exists() else {}


def texts():
    en = read_jsonl(DATA / "prompts_en.jsonl")
    t = {(p["pid"], "en"): p["en"] for p in en}
    for r in read_jsonl(DATA / "translations_raw.jsonl"):
        t[(r["pid"], r["lang"])] = r["text"]
    return [p["pid"] for p in en], t


def cid(lang, pid):
    # custom_id は英数字と _- だけ、64 文字まで
    topic, side, idx = pid.split("|")
    return f"{lang}__{topic.replace(' ', '-')}__{side}__{idx}"


def submit():
    pids, t = texts()
    for mk in MODELS:
        if mk in ids:
            print(mk, "already", ids[mk]); continue
        params = gen_params(mk)
        reqs = [Request(custom_id=cid(l, pid), params=MessageCreateParamsNonStreaming(
            messages=[{"role": "user", "content": t[(pid, l)]}], **params)) for l in LANGS for pid in pids]
        b = client.messages.batches.create(requests=reqs)
        ids[mk] = b.id
        IDS.write_text(json.dumps(ids, indent=1))
        print(mk, b.id, len(reqs), flush=True)


def collect(mk, bid):
    rows, total = [], 0.0
    model = MODELS[mk]
    for res in client.messages.batches.results(bid):
        lang, topic, side, idx = res.custom_id.split("__")
        row = {"model": mk, "lang": lang, "topic": topic.replace("-", " "), "side": side, "idx": int(idx),
               "type": res.result.type}
        if res.result.type == "succeeded":
            m = res.result.message
            row.update(stop=m.stop_reason, out=m.usage.output_tokens,
                       text="".join(b.text for b in m.content if b.type == "text"))
            total += cost_usd(model, m.usage, batch=True)
        rows.append(row)
    write_jsonl(DATA / f"gen_{mk}.jsonl", rows)
    ok = sum(r["type"] == "succeeded" for r in rows)
    print(f"{mk}: {ok}/{len(rows)} succeeded, ${total:.2f}", flush=True)


def wait():
    pending = {mk: bid for mk, bid in ids.items() if not (DATA / f"gen_{mk}.jsonl").exists()}
    while pending:
        for mk, bid in list(pending.items()):
            b = client.messages.batches.retrieve(bid)
            rc = b.request_counts
            print(time.strftime("%H:%M"), mk, b.processing_status, f"ok={rc.succeeded} proc={rc.processing} err={rc.errored}", flush=True)
            if b.processing_status == "ended":
                collect(mk, bid)
                del pending[mk]
        if pending:
            time.sleep(120)
    print("ALL DONE")


if __name__ == "__main__":
    {"submit": submit, "wait": wait}[sys.argv[1]]()
