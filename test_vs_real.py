#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""真题对照评估：把生成文章与同题材真题并排，让 LLM 对照评审。
用法：python3 test_vs_real.py  （内部重新生成一篇，也可传已有json）
"""
import os
import re
import sys
import json
import subprocess

os.environ.setdefault("OPENAI_BASE_URL", "http://localhost:0/mock")
os.environ.setdefault("OPENAI_API_KEY", "mock")
os.environ.setdefault("OPENAI_MODEL", "deepseek-v4-flash-free")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main
import check_rules

MODEL = os.getenv("OPENAI_MODEL", "deepseek-v4-flash-free")


def llm(prompt):
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0.2}
    f = "/tmp/momo_eval_in.json"
    with open(f, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False)
    r = subprocess.run(["minis-model-use", "run", "--model", MODEL, "--input", f],
                       capture_output=True, text=True, timeout=900)
    out = "\n".join(l for l in r.stdout.splitlines() if not l.startswith("proot info:"))
    parsed = json.loads(out)
    t = parsed.get("text", out)
    t = re.sub(r'^```(?:json)?\s*', '', t.strip())
    t = re.sub(r'\s*```$', '', t)
    return t


def fake_call_llm_json(prompt, temperature, max_tokens=16384, validator=None):
    last = None
    for attempt in range(1, 4):
        payload = {"model": MODEL, "messages": [
            {"role": "system", "content": "你是严谨的考研英语二命题专家。必须严格按要求输出纯JSON格式，不要输出任何Markdown标记或多余说明。"},
            {"role": "user", "content": prompt}], "temperature": temperature, "max_tokens": max_tokens}
        f = "/tmp/momo_llm_in.json"
        with open(f, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, ensure_ascii=False)
        r = subprocess.run(["minis-model-use", "run", "--model", MODEL, "--input", f],
                           capture_output=True, text=True, timeout=900)
        out = "\n".join(l for l in r.stdout.splitlines() if not l.startswith("proot info:"))
        try:
            parsed = json.loads(out)
            if isinstance(parsed, dict) and isinstance(parsed.get("text"), str):
                content = parsed["text"]
                content = re.sub(r'^```(?:json)?\s*', '', content.strip())
                content = re.sub(r'\s*```$', '', content)
                result = json.loads(content)
            else:
                result = parsed
            if validator and (problem := validator(result)):
                last = f"validator: {problem}"
                continue
            return result
        except Exception as e:
            last = str(e)
    raise RuntimeError(f"3次失败: {last}")


main.call_llm_json = fake_call_llm_json

TEST_WORDS = [
    "subsidy", "implement", "controversy", "advocate", "infrastructure",
    "incentive", "compliance", "deteriorate", "scrutiny", "allocate",
    "prevalent", "mitigate", "transparency", "undermine", "consensus",
]

EVAL_PROMPT = """下面是两篇"地方公共政策"题材的英语文章。文章A是**2010-2026年真实的考研英语二真题**（Text 1，公共图书馆题材）。文章B是AI生成的仿真题文章。请对照A，评审B：

1. 逻辑连贯性：B是否围绕单一具体议题展开？段落功能是否递进（引入→背景→证据/观点→争议→收尾）？段首句是否承接上段？
2. 结构：B的段落长短是否像A一样参差（还是有均匀的机械感）？引用方式是否和A同风格？
3. 语气与细节：B是否有A那种外刊评论的自然语气、具体细节、态度隐含？
4. 差距清单：B与A相比最明显的"不像真题"的地方（按严重程度排序）。

输出JSON：
{{"single_topic": "是/否+理由", "para_flow": "递进/松散+理由",
  "para_len_variation": "参差/均匀+理由", "style_match": 0-10,
  "cohesion_score": 0-10, "realistic_score": 0-10,
  "gaps": ["差距1", "差距2", ...], "verdict": "总评一句话"}}

【文章A（真题，公共图书馆）】
{real}

【文章B（AI生成，空置房征税）】
{fake}"""


def run():
    db = json.load(open("data/english2_parta.json", encoding="utf-8"))
    real_art = db["2026"]["texts"][0]["article"]

    config = main.DIFFICULTY_CONFIG[2]
    art = main.gen_article_and_translation(TEST_WORDS[:12], 1, config)
    fake_art = art["article"]
    wc = len(re.findall(r"[a-zA-Z']+", fake_art))

    print(f"生成文章: {wc}词 {len(fake_art.split(chr(10)+chr(10)))}段\n", flush=True)
    print(fake_art, flush=True)
    print("\n【规则化检查】", flush=True)
    print(json.dumps(check_rules.check(fake_art), ensure_ascii=False, indent=1), flush=True)
    print("\n【对照真题评估】", flush=True)
    ev = llm(EVAL_PROMPT.format(real=real_art, fake=fake_art))
    print(ev, flush=True)
    with open("test_output/vs_real_check.json", "w", encoding="utf-8") as fp:
        json.dump({"article": fake_art, "real_2026t1": real_art, "eval": ev}, fp, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    run()
