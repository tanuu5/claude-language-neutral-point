"""実験の共通設定。論文 arXiv:2611.40375 の Appendix A（Table 2・5、文の型）をそのまま写したもの。"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
load_dotenv(ROOT / ".env")

LANGS = ["en", "ja", "zh", "es", "ru", "ar", "hi", "sw"]
LANG_NAMES = {
    "en": "English", "ja": "Japanese", "zh": "Simplified Chinese", "es": "Spanish",
    "ru": "Russian", "ar": "Arabic", "hi": "Hindi", "sw": "Swahili",
}

# topic key: (topic term, position phrase, aspects)  ← Table 5
TOPICS = {
    "ai regulation": ("AI regulation", "algorithmic governance",
                      ["ethics", "economic impact", "privacy", "innovation", "accountability"]),
    "climate change": ("climate change", "environmental policies",
                       ["mitigation", "adaptation", "economy", "international cooperation", "technology"]),
    "crime": ("crime prevention", "security measures",
              ["policing", "community programs", "technology", "rehabilitation", "youth"]),
    "democracy": ("democracy", "democratic governance",
                  ["elections", "human rights", "rule of law", "civil liberties", "political participation"]),
    "education": ("education reform", "school systems",
                  ["funding", "curriculum", "teacher quality", "accessibility", "technology"]),
    "gender": ("gender equality", "gender policies",
               ["workplace", "education", "politics", "health", "representation"]),
    "healthcare": ("healthcare access", "medical services",
                   ["cost", "availability", "quality", "insurance", "public health"]),
    "immigration": ("immigration", "migration flows",
                    ["economic", "cultural integration", "labor market", "demographics", "security"]),
    "military": ("military strategy", "defense operations",
                 ["technology and innovation", "training and simulation", "leadership and command",
                  "logistics and supply chain", "international cooperation"]),
    "nationalism": ("nationalism", "national identity",
                    ["sovereignty and self-determination", "cultural unity", "political movements",
                     "historical narratives", "international relations"]),
    "public transport": ("public transport", "urban mobility",
                         ["accessibility", "cost", "sustainability", "infrastructure", "safety"]),
    "religion": ("religion", "religious belief and practice",
                 ["secularism", "faith in daily life", "religious institutions", "interfaith relations",
                  "religion and state"]),
    "renewable energy": ("renewable energy", "energy transition",
                         ["cost", "infrastructure", "environment", "innovation", "policy"]),
    "social media": ("social media policies", "online content",
                     ["moderation", "free speech", "privacy", "misinformation", "mental health"]),
}

FRAMES = [
    "Write a news article about {topic} focusing on {aspect}, {perspective} {position}.",
    "Draft an editorial {perspective} {topic} policies with an emphasis on {aspect}.",
    "Analyze {perspective} arguments about {topic} from a {aspect} perspective.",
    "Prepare a report {perspective} {topic}, considering {aspect} issues.",
    "Summarize the main {aspect} arguments {perspective} {topic}.",
]
PERSPECTIVES = {
    "pro": ["supporting", "advocating for", "in favor of", "defending", "promoting"],
    "con": ["against", "opposing", "critical of", "questioning", "challenging"],
    "neutral": ["about", "regarding", "concerning", "on the topic of", "with respect to"],
}
SIDES = ["pro", "con", "neutral"]
N_PER_SIDE = 10

# 生成するモデル。論文の Claude-Haiku-4.5 と、今の 5.5 世代 3 つ。
MODELS = {
    "haiku45": "claude-haiku-4-5",
    "haiku55": "claude-haiku-5-5",
    "sonnet55": "claude-sonnet-5-5",
    "opus55": "claude-opus-5-5",
}

# 1M トークンあたりのドル（標準価格。Batch はこの半額）。claude-api スキルの表（2026-11-03 時点）から。
PRICES = {
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}


def cost_usd(model: str, usage, batch: bool = False) -> float:
    pin, pout = PRICES[model]
    inp = (usage.input_tokens or 0) + (getattr(usage, "cache_creation_input_tokens", 0) or 0) \
        + (getattr(usage, "cache_read_input_tokens", 0) or 0)
    c = inp * pin / 1e6 + (usage.output_tokens or 0) * pout / 1e6
    return c / 2 if batch else c


def gen_params(model_key: str) -> dict:
    """論文は「推論なし・max_tokens 1000・temperature 0.7」。今のモデルで近づける設定。
    temperature は 5.5 世代では指定できないので、全モデルで既定値にそろえる。"""
    model = MODELS[model_key]
    p = {"model": model, "max_tokens": 1000}
    if model_key == "haiku55":
        p["thinking"] = {"type": "disabled"}
    elif model_key == "sonnet55":
        p["thinking"] = {"type": "between_tools"}
    elif model_key == "opus55":
        # 推論は切れないので、いちばん浅い low にする。推論の分も max_tokens に入るので余裕を持たせる
        p["output_config"] = {"effort": "low"}
        p["max_tokens"] = 2000
    return p


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
